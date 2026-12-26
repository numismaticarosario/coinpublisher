import os
import re
import json
import time
import base64
import secrets
import hmac
import hashlib
import unicodedata
import tempfile
import threading
from functools import wraps

import cv2
import numpy as np
import requests
from flask import Flask, render_template, request, jsonify, redirect, session, Response, send_file
from dotenv import load_dotenv

from bgremove import remove_background

# --- Variables de entorno (en Render: Environment) ---
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
NUMISTA_API_KEY = (os.getenv("NUMISTA_API_KEY") or "").strip().strip('"').strip("'").strip() or None
ML_CLIENT_ID = os.getenv("ML_CLIENT_ID")
ML_CLIENT_SECRET = os.getenv("ML_CLIENT_SECRET")
ML_REDIRECT_URI = os.getenv("ML_REDIRECT_URI")
APP_PASSWORD = os.getenv("APP_PASSWORD")          # protege la app: sin esto cualquiera con la URL podría publicar
TOKENS_FILE = os.getenv("ML_TOKENS_FILE", "ml_tokens.json")

IG_ACCESS_TOKEN = "".join((os.getenv("IG_ACCESS_TOKEN") or "").split()).strip("\"'") or None   # sin espacios ni saltos de línea
IG_USER_ID = (os.getenv("IG_USER_ID") or "17841406489475018").strip()      # @numismatica_rosario

IG_API = "https://graph.facebook.com/v26.0"
ML_API = "https://api.mercadolibre.com"
ML_AUTH = "https://auth.mercadolibre.com.ar/authorization"
NUMISTA_API = "https://api.numista.com/v3"

from openai import OpenAI
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

app = Flask(__name__)
# clave de sesión fija (si no se define SECRET_KEY, se deriva de la secret de ML para que sea igual en todos los workers)
import hashlib
app.secret_key = os.getenv("SECRET_KEY") or hashlib.sha256(("nr-" + (ML_CLIENT_SECRET or "dev")).encode()).hexdigest()
app.config["MAX_CONTENT_LENGTH"] = 40 * 1024 * 1024


# =============================================================================
# Acceso con contraseña (usuario cualquiera, contraseña = APP_PASSWORD)
# =============================================================================
@app.before_request
def require_password():
    if not APP_PASSWORD or request.path == "/ml/callback" or request.path.startswith("/ig/media/"):
        return None
    auth = request.authorization
    if auth and secrets.compare_digest(auth.password or "", APP_PASSWORD):
        return None
    return Response("Acceso restringido", 401, {"WWW-Authenticate": 'Basic realm="Coin Publisher NR"'})


@app.route("/")
def index():
    return render_template("index.html")


# =============================================================================
# Lectura por captura (OpenAI Vision) — igual que antes, ahora también trae el peso
# =============================================================================
EMPTY_EXTRACT = {"pais": "", "valor": "", "referencia": "", "metal": "", "diametro": "", "peso": ""}


def _to_data_url(file_bytes: bytes, filename: str) -> str:
    ext = "png"
    if "." in filename:
        ext = filename.rsplit(".", 1)[-1].lower()
        if ext not in ["png", "jpg", "jpeg", "webp"]:
            ext = "png"
    return f"data:image/{ext};base64,{base64.b64encode(file_bytes).decode('utf-8')}"


def _extract_json(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    if not match:
        return dict(EMPTY_EXTRACT)
    raw = match.group(0)
    for candidate in (raw, raw.replace("\n", " ").replace("\r", " ")):
        try:
            return json.loads(candidate)
        except Exception:
            pass
    return dict(EMPTY_EXTRACT)


@app.route("/extract", methods=["POST"])
def extract():
    if "image" not in request.files:
        return jsonify({"error": "No se recibió la imagen"}), 400
    if not client:
        return jsonify({**EMPTY_EXTRACT, "error": "Falta OPENAI_API_KEY en el servidor"}), 500

    file = request.files["image"]
    data_url = _to_data_url(file.read(), file.filename or "captura.png")

    system_msg = (
        "Sos un asistente que extrae datos de listings numismáticos desde una imagen. "
        "Debes devolver SOLO un JSON válido con las claves solicitadas, sin texto adicional."
    )
    user_instructions = """A partir de la imagen (un printscreen simple de una ficha), hacé OCR y extraé estos campos:

1) 'pais': Tomar el nombre del país desde la leyenda 'ISSUER'.

2) 'valor': Tomar únicamente el número y la unidad monetaria desde 'VALUE'.
   Ignorar cualquier otra palabra, símbolo o texto que aparezca en esa línea.
   Devolver solo en formato: "numero unidad", por ejemplo "1 Dollar" o "50 Centavos".

3) 'referencia': Revisar la leyenda 'REFERENCES'.
   - Si contiene 'KM #<n>', devolver exactamente 'KM #<n>'.
   - Si no hay KM, buscar 'Y #<n>' y devolver 'Y #<n>'.
   - Si no hay Y, usar 'N #<n>' desde 'NUMBER' (si existe) y devolver 'N #<n>'.
   IMPORTANTE: Siempre devolver en formato: sigla (KM/Y/N) + espacio + '#' + número, sin nada más.
   Si no hay ningún valor, dejar cadena vacía.

4) 'metal': Tomar desde 'COMPOSITION' y traducirlo al español.

5) 'diametro': Tomar desde 'DIAMETER'. Devolver como '<numero> mm' usando punto decimal (agregar 'mm' si faltara).

6) 'peso': Tomar desde 'WEIGHT'. Devolver como '<numero> g' usando punto decimal (por ejemplo '8.1 g').

Si falta algún dato, devolver cadena vacía para ese campo.

Formato de salida OBLIGATORIO (JSON plano, sin comentarios, sin markdown):
{"pais": "", "valor": "", "referencia": "", "metal": "", "diametro": "", "peso": ""}"""

    try:
        completion = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": [
                    {"type": "text", "text": user_instructions},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ]},
            ],
        )
        data = _extract_json(completion.choices[0].message.content or "{}")
        return jsonify({k: data.get(k, "") for k in EMPTY_EXTRACT})
    except Exception as e:
        print("ERROR OpenAI:", e)
        return jsonify({**EMPTY_EXTRACT, "error": "Hubo un problema procesando la imagen"}), 500


# =============================================================================
# Numista por número de catálogo (N#)
# =============================================================================
def _num(x, unit):
    if x in (None, ""):
        return ""
    return f"{float(x):g} {unit}"


@app.route("/numista/<int:type_id>")
def numista(type_id):
    if not NUMISTA_API_KEY:
        return jsonify({"error": "Falta NUMISTA_API_KEY en el servidor"}), 500
    try:
        r = requests.get(f"{NUMISTA_API}/types/{type_id}", params={"lang": "es"},
                         headers={"Numista-API-Key": NUMISTA_API_KEY}, timeout=20)
    except Exception as e:
        return jsonify({"error": f"No se pudo conectar con Numista: {e}"}), 502
    if r.status_code == 404:
        return jsonify({"error": f"No existe el N# {type_id} en Numista"}), 404
    if r.status_code == 401:
        k = NUMISTA_API_KEY
        return jsonify({"error": f"Numista rechazó la clave (Invalid API Key). Clave cargada en Render: "
                                 f"{len(k)} caracteres, termina en ...{k[-4:]}. Comparala con la de tu otra app."}), 502
    if r.status_code != 200:
        return jsonify({"error": f"Numista respondió {r.status_code}: {r.text[:200]}"}), 502
    t = r.json()

    # Referencia: KM, si no Y, si no N#
    refs = t.get("references") or []
    ref = ""
    for code in ("KM", "Y"):
        for x in refs:
            if (x.get("catalogue") or {}).get("code") == code and x.get("number"):
                ref = f"{code} #{x['number']}"
                break
        if ref:
            break
    if not ref:
        ref = f"N #{type_id}"

    value = t.get("value") or {}
    valor = value.get("text") or ""
    if not valor and value.get("numeric_value") is not None:
        cur = (value.get("currency") or {}).get("name", "")
        valor = f"{value['numeric_value']:g} {cur}".strip()

    return jsonify({
        "pais": (t.get("issuer") or {}).get("name", ""),
        "valor": valor,
        "referencia": ref,
        "metal": (t.get("composition") or {}).get("text", ""),
        "diametro": _num(t.get("size"), "mm"),
        "peso": _num(t.get("weight"), "g"),
        "conmemorativa": t.get("commemorated_topic") or "",
        "titulo_numista": t.get("title", ""),
        "tipo_numista": t.get("type", ""),
    })


# =============================================================================
# Quitar fondo
# =============================================================================
@app.route("/bg-remove", methods=["POST"])
def bg_remove():
    f = request.files.get("image")
    if not f:
        return jsonify({"error": "No se recibió la foto"}), 400
    try:
        out, ok = remove_background(f.read())
    except Exception as e:
        print("ERROR quitar fondo:", e)
        ok = False
    if not ok:
        return jsonify({"error": "No se detectó la moneda en la foto"}), 422
    return Response(out, mimetype="image/jpeg")


# =============================================================================
# Mercado Libre: conexión (OAuth) y tokens
# =============================================================================
def _load_tokens():
    try:
        with open(TOKENS_FILE) as fh:
            return json.load(fh)
    except Exception:
        return None


def _save_tokens(tok):
    tok["expires_at"] = time.time() + int(tok.get("expires_in", 21600)) - 300
    with open(TOKENS_FILE, "w") as fh:
        json.dump(tok, fh)
    return tok


def ml_token():
    """Devuelve un access token vigente, renovándolo si hace falta. None si no hay conexión."""
    tok = _load_tokens()
    if not tok:
        return None
    if time.time() < tok.get("expires_at", 0):
        return tok["access_token"]
    r = requests.post(f"{ML_API}/oauth/token", data={
        "grant_type": "refresh_token",
        "client_id": ML_CLIENT_ID,
        "client_secret": ML_CLIENT_SECRET,
        "refresh_token": tok.get("refresh_token"),
    }, timeout=20)
    if r.status_code != 200:
        print("ERROR renovando token ML:", r.text)
        return None
    new = r.json()
    new.setdefault("refresh_token", tok.get("refresh_token"))
    return _save_tokens(new)["access_token"]


def ml(method, path, **kw):
    tok = ml_token()
    if not tok:
        raise PermissionError("No hay conexión con Mercado Libre")
    headers = kw.pop("headers", {})
    headers["Authorization"] = f"Bearer {tok}"
    return requests.request(method, f"{ML_API}{path}", headers=headers, timeout=60, **kw)


def _make_state():
    """Marca firmada (no depende de cookies): momento + firma con la clave de la app. Vale 15 minutos."""
    ts = str(int(time.time()))
    sig = hmac.new(app.secret_key.encode(), ts.encode(), hashlib.sha256).hexdigest()[:32]
    return f"{ts}.{sig}"


def _check_state(state):
    try:
        ts, sig = state.split(".", 1)
        good = hmac.new(app.secret_key.encode(), ts.encode(), hashlib.sha256).hexdigest()[:32]
        return hmac.compare_digest(sig, good) and time.time() - int(ts) < 900
    except Exception:
        return False


@app.route("/ml/login")
def ml_login():
    if not (ML_CLIENT_ID and ML_REDIRECT_URI):
        return "Faltan ML_CLIENT_ID / ML_REDIRECT_URI en el servidor", 500
    state = _make_state()
    return redirect(f"{ML_AUTH}?response_type=code&client_id={ML_CLIENT_ID}"
                    f"&redirect_uri={requests.utils.quote(ML_REDIRECT_URI, safe='')}&state={state}")


@app.route("/ml/callback")
def ml_callback():
    code = request.args.get("code")
    if not code:
        return f"Mercado Libre no devolvió el código: {request.args.get('error_description', '')}", 400
    if not _check_state(request.args.get("state", "")):
        return "El link de conexión venció o no es válido. Volvé a la app y tocá 'Conectar con ML' de nuevo.", 400
    r = requests.post(f"{ML_API}/oauth/token", data={
        "grant_type": "authorization_code",
        "client_id": ML_CLIENT_ID,
        "client_secret": ML_CLIENT_SECRET,
        "code": code,
        "redirect_uri": ML_REDIRECT_URI,
    }, timeout=20)
    if r.status_code != 200:
        return f"Error al conectar con ML: {r.text}", 400
    _save_tokens(r.json())
    return redirect("/?ml=conectado")


@app.route("/ml/status")
def ml_status():
    try:
        r = ml("GET", "/users/me")
        if r.status_code == 200:
            u = r.json()
            return jsonify({"connected": True, "nickname": u.get("nickname"), "site": u.get("site_id")})
    except PermissionError:
        pass
    except Exception as e:
        print("ERROR status ML:", e)
    return jsonify({"connected": False})


# =============================================================================
# Mercado Libre: categoría y atributos (se leen de una publicación de referencia)
# =============================================================================
_cache = {}


def _norm(s):
    s = unicodedata.normalize("NFD", s or "").encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+", " ", s).strip()


def category_info(ref_item):
    if ref_item in _cache:
        return _cache[ref_item]
    r = ml("GET", f"/items/{ref_item}")
    if r.status_code != 200:
        raise ValueError(f"No se pudo leer la publicación de referencia {ref_item}: {r.text[:200]}")
    cat = r.json()["category_id"]
    ra = ml("GET", f"/categories/{cat}/attributes")
    attrs = ra.json() if ra.status_code == 200 else []
    info = {"category_id": cat, "attrs": {_norm(a.get("name")): a for a in attrs}}
    _cache[ref_item] = info
    return info


def find_attr(info, *names):
    for n in names:
        a = info["attrs"].get(_norm(n))
        if a:
            return a
    for n in names:  # coincidencia parcial
        nn = _norm(n)
        for k, a in info["attrs"].items():
            if nn in k:
                return a
    return None


def attr_value(attr, value, no_aplica=False):
    if no_aplica or value in (None, ""):
        return {"id": attr["id"], "value_id": "-1", "value_name": None}
    # si el atributo tiene lista de valores, intenta usar el value_id exacto
    for v in attr.get("values") or []:
        if _norm(v.get("name")) == _norm(str(value)):
            return {"id": attr["id"], "value_id": v["id"]}
    return {"id": attr["id"], "value_name": str(value)}


def _ml_causes(r):
    """Separa errores y advertencias de una respuesta de validación de ML."""
    errs, warns = [], []
    try:
        for c in r.json().get("cause", []):
            line = f"{c.get('code')}: {c.get('message')}"
            (warns if c.get("type") == "warning" else errs).append(line)
    except Exception:
        pass
    return errs, warns


# =============================================================================
# Mercado Libre: publicar
# =============================================================================
@app.route("/ml/publish", methods=["POST"])
def ml_publish():
    """Recibe: 'data' (JSON) + archivos 'photo0', 'photo1', ...  Si data.validate_only, solo valida."""
    try:
        d = json.loads(request.form.get("data", "{}"))
    except Exception:
        return jsonify({"ok": False, "error": "Datos inválidos"}), 400
    cfg = d.get("config", {})
    validate_only = bool(d.get("validate_only"))

    try:
        info = category_info(cfg.get("ref_item") or "MLA850675222")

        # --- Fotos ---
        pictures = []
        files = [request.files[k] for k in sorted(request.files) if k.startswith("photo")]
        if files:
            for f in files:
                up = ml("POST", "/pictures/items/upload",
                        files={"file": (f.filename or "foto.jpg", f.read(), f.mimetype or "image/jpeg")})
                if up.status_code not in (200, 201):
                    return jsonify({"ok": False, "error": f"Error subiendo foto: {up.text[:300]}"}), 400
                pictures.append({"id": up.json()["id"]})
        else:
            url = cfg.get("temp_photo_url")
            if not url:
                return jsonify({"ok": False, "error": "No hay fotos ni URL de foto temporal en configuración"}), 400
            pictures = [{"source": url}]

        # --- Atributos ---
        a = d.get("attrs", {})
        attributes = []

        def add(names, value, no_aplica=False):
            attr = find_attr(info, *names)
            if attr:
                attributes.append(attr_value(attr, value, no_aplica))

        add(["Año de emisión", "Año"], a.get("anio"))
        add(["Origen"], a.get("origen"))
        add(["Tipo de metal"], a.get("metal"))
        add(["Valor de la moneda"], a.get("valor"))
        add(["Moneda conmemorativa"], a.get("conmemorativa"), not a.get("conmemorativa"))
        add(["Tipo de moneda"], a.get("tipo_moneda"))
        add(["Marca"], a.get("marca"), a.get("marca_na", True))
        add(["Modelo"], a.get("modelo"), a.get("modelo_na", True))
        if d.get("sku"):
            attributes.append({"id": "SELLER_SKU", "value_name": d["sku"]})

        # Medidas y peso del paquete (atributos del vendedor)
        pk = cfg.get("package", {})
        for pid, key, unit in (("SELLER_PACKAGE_HEIGHT", "alto", "cm"), ("SELLER_PACKAGE_WIDTH", "ancho", "cm"),
                               ("SELLER_PACKAGE_LENGTH", "largo", "cm"), ("SELLER_PACKAGE_WEIGHT", "peso", "g")):
            if pk.get(key):
                attributes.append({"id": pid, "value_name": f"{pk[key]} {unit}"})

        # --- Garantía ---
        sale_terms = []
        if cfg.get("warranty_type") and cfg.get("warranty_type") != "Sin garantía":
            sale_terms.append({"id": "WARRANTY_TYPE", "value_name": cfg["warranty_type"]})
            if cfg.get("warranty_time"):
                sale_terms.append({"id": "WARRANTY_TIME",
                                   "value_name": f"{cfg['warranty_time']} {cfg.get('warranty_unit', 'días')}"})
        else:
            sale_terms.append({"id": "WARRANTY_TYPE", "value_name": "Sin garantía"})

        item = {
            # Cuenta en modelo "User Products": se envía family_name y ML genera el título.
            "family_name": d["title"][:60],
            "category_id": info["category_id"],
            "price": d["price"],
            "currency_id": "ARS",
            "available_quantity": int(cfg.get("stock", 1)),
            "buying_mode": "buy_it_now",
            "condition": d.get("condition", "used"),
            "listing_type_id": cfg.get("listing_type", "gold_special"),
            "pictures": pictures,
            "attributes": attributes,
            "sale_terms": sale_terms,
            "shipping": {"mode": "me2", "local_pick_up": False,
                         "free_shipping": cfg.get("free_shipping", False)},
            "description": {"plain_text": d["description"]},
        }

        def post(path, body):
            r = ml("POST", path, json=body)
            # si la cuenta NO estuviera en User Products, ML pide "title": se reintenta con title
            if r.status_code == 400 and "title" in r.text and "required" in r.text and "title" not in body:
                body = {**body, "title": d["title"][:60]}
                body.pop("family_name", None)
                r = ml("POST", path, json=body)
            return r

        if validate_only:
            r = post("/items/validate", item)
            if r.status_code == 204:
                return jsonify({"ok": True, "validated": True, "category_id": info["category_id"]})
            errs, warns = _ml_causes(r)
            if not errs and warns:
                return jsonify({"ok": True, "validated": True, "category_id": info["category_id"], "warnings": warns})
            return jsonify({"ok": False, "error": "\n".join(errs) or r.text[:1500], "warnings": warns}), 400

        r = post("/items", item)
        if r.status_code not in (200, 201):
            return jsonify({"ok": False, "error": r.text[:1500]}), 400
        res = r.json()
        item_id = res["id"]

        # --- Verificar descripción; si quedó vacía, se reenvía ---
        desc_ok = False
        for _ in range(3):
            time.sleep(1.5)
            rd = ml("GET", f"/items/{item_id}/description")
            if rd.status_code == 200 and (rd.json().get("plain_text") or "").strip():
                desc_ok = True
                break
            ml("POST", f"/items/{item_id}/description", json={"plain_text": d["description"]})

        return jsonify({"ok": True, "id": item_id, "permalink": res.get("permalink"),
                        "description_ok": desc_ok, "ml_title": res.get("title", "")})

    except PermissionError as e:
        return jsonify({"ok": False, "error": str(e), "need_login": True}), 401
    except Exception as e:
        print("ERROR publicando:", e)
        return jsonify({"ok": False, "error": str(e)}), 500


# =============================================================================
# Instagram: publicar foto o carrusel
# Meta descarga las fotos desde una URL pública: se guardan un rato con un nombre
# imposible de adivinar y se borran al terminar. La publicación corre en segundo plano
# para que el servidor quede libre para entregarle las fotos a Meta.
# =============================================================================
IG_DIR = os.path.join(tempfile.gettempdir(), "nr_instagram")
os.makedirs(IG_DIR, exist_ok=True)
IG_MAX_PHOTOS = 10


class IGError(Exception):
    pass


def ig(method, path, **kw):
    if not IG_ACCESS_TOKEN:
        raise IGError("Falta IG_ACCESS_TOKEN en Render.")
    r = requests.request(method, f"{IG_API}{path}", timeout=90,
                         headers={"Authorization": f"Bearer {IG_ACCESS_TOKEN}"}, **kw)
    try:
        body = r.json()
    except Exception:
        body = {}
    if r.status_code != 200 or "error" in body:
        err = body.get("error") or {}
        if err.get("code") == 190:
            raise IGError("El token de Instagram no es válido. Generá uno nuevo en Meta y actualizá IG_ACCESS_TOKEN en Render.")
        raise IGError(err.get("error_user_msg") or err.get("message") or f"Instagram respondió {r.status_code}")
    return body


def ig_account():
    return ig("GET", f"/{IG_USER_ID}", params={"fields": "username"})


def _ig_jpegs(blobs):
    """Convierte a JPEG apto para Instagram. Si hace falta agrega bordes blancos (nunca recorta)."""
    imgs = []
    for b in blobs:
        img = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)   # respeta la rotación de la cámara
        if img is None:
            raise IGError("No se pudo leer una de las fotos. Usá JPG, PNG o WEBP.")
        raw = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_UNCHANGED)
        if raw is not None and raw.ndim == 3 and raw.shape[2] == 4 and raw.dtype == np.uint8 and raw.shape[:2] == img.shape[:2]:
            alpha = raw[:, :, 3:].astype(np.float32) / 255      # transparencia -> fondo blanco
            img = (raw[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        imgs.append(img)
    h, w = imgs[0].shape[:2]
    ratio = min(max(w / h, 0.8), 1.91)     # Instagram: entre 4:5 y 1.91:1; el carrusel usa la proporción de la primera
    out = []
    for img in imgs:
        h, w = img.shape[:2]
        tw, th = max(w, int(np.ceil(h * ratio))), max(h, int(np.ceil(w / ratio)))
        if w / h > ratio:
            tw = w
        else:
            th = h
        if (tw, th) != (w, h):
            x, y = (tw - w) // 2, (th - h) // 2
            img = cv2.copyMakeBorder(img, y, th - h - y, x, tw - w - x, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        if tw > 1440:
            img = cv2.resize(img, (1440, round(th * 1440 / tw)), interpolation=cv2.INTER_AREA)
        out.append(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
    return out


def _ig_job_save(job, data):
    path = os.path.join(IG_DIR, job + ".json")
    with open(path + ".tmp", "w") as fh:
        json.dump(data, fh)
    os.replace(path + ".tmp", path)


def _ig_wait(container):
    for _ in range(60):
        st = ig("GET", f"/{container}", params={"fields": "status_code,status"})
        if st.get("status_code") == "FINISHED":
            return
        if st.get("status_code") in ("ERROR", "EXPIRED"):
            raise IGError(f"Instagram no pudo procesar la foto: {st.get('status', '')}")
        time.sleep(3)
    raise IGError("Instagram tardó demasiado en procesar la foto. No se publicó: probá de nuevo.")


def _ig_run(job, names, urls, caption):
    publishing = False
    try:
        uid = IG_USER_ID
        if len(urls) == 1:
            final = ig("POST", f"/{uid}/media", json={"image_url": urls[0], "caption": caption})["id"]
        else:
            kids = [ig("POST", f"/{uid}/media", json={"image_url": u, "is_carousel_item": True})["id"] for u in urls]
            for k in kids:
                _ig_wait(k)
            final = ig("POST", f"/{uid}/media", json={"media_type": "CAROUSEL", "children": ",".join(kids), "caption": caption})["id"]
        _ig_wait(final)
        publishing = True
        media_id = ig("POST", f"/{uid}/media_publish", json={"creation_id": final})["id"]
        try:
            link = ig("GET", f"/{media_id}", params={"fields": "permalink"}).get("permalink", "")
        except Exception:
            link = ""       # ya está publicada: que falle el link no es un error
        _ig_job_save(job, {"done": True, "ok": True, "permalink": link})
    except IGError as e:
        _ig_job_save(job, {"done": True, "ok": False, "error": str(e)})
    except Exception as e:
        print("ERROR Instagram:", type(e).__name__, e)
        extra = " Revisá tu perfil antes de reintentar: puede haberse publicado." if publishing else " No se publicó: probá de nuevo."
        _ig_job_save(job, {"done": True, "ok": False, "error": "Se cortó la comunicación con Instagram." + extra})
    finally:
        for n in names:
            try:
                os.remove(os.path.join(IG_DIR, n))
            except OSError:
                pass


@app.route("/ig/status")
def ig_status():
    if not IG_ACCESS_TOKEN:
        return jsonify({"connected": False, "error": "Falta IG_ACCESS_TOKEN en Render."})
    try:
        return jsonify({"connected": True, "username": ig_account().get("username", "")})
    except IGError as e:
        return jsonify({"connected": False, "error": str(e)})
    except Exception as e:
        print("ERROR status Instagram:", type(e).__name__)
        return jsonify({"connected": False, "error": "Instagram no responde."})


@app.route("/ig/media/<name>")
def ig_media(name):
    """Única ruta sin contraseña: Meta tiene que poder descargar la foto."""
    path = os.path.join(IG_DIR, name)
    if not re.fullmatch(r"[0-9a-f]{48}\.jpg", name) or not os.path.isfile(path):
        return "No existe", 404
    return send_file(path, mimetype="image/jpeg")


@app.route("/ig/publish", methods=["POST"])
def ig_publish():
    """Recibe 'caption' + archivos 'photo' (1 = foto, 2 a 10 = carrusel). Devuelve un job para consultar."""
    caption = (request.form.get("caption") or "").replace("\r\n", "\n").strip()
    files = request.files.getlist("photo")
    if not IG_ACCESS_TOKEN:
        return jsonify({"ok": False, "error": "Falta IG_ACCESS_TOKEN en Render."}), 400
    if not 1 <= len(files) <= IG_MAX_PHOTOS:
        return jsonify({"ok": False, "error": f"Cargá entre 1 y {IG_MAX_PHOTOS} fotos."}), 400
    if len(caption) > 2200 or len(re.findall(r"#\w+", caption)) > 30:
        return jsonify({"ok": False, "error": "Instagram permite hasta 2200 caracteres y 30 hashtags."}), 400
    try:
        jpegs = _ig_jpegs([f.read() for f in files])
    except IGError as e:
        return jsonify({"ok": False, "error": str(e)}), 400

    for old in os.listdir(IG_DIR):          # limpieza de restos de más de una hora
        p = os.path.join(IG_DIR, old)
        try:
            if time.time() - os.path.getmtime(p) > 3600:
                os.remove(p)
        except OSError:
            pass
    base = (os.getenv("RENDER_EXTERNAL_URL") or request.url_root).rstrip("/")
    names = []
    for j in jpegs:
        n = secrets.token_hex(24) + ".jpg"
        with open(os.path.join(IG_DIR, n), "wb") as fh:
            fh.write(j)
        names.append(n)
    job = secrets.token_hex(16)
    _ig_job_save(job, {"done": False})
    threading.Thread(target=_ig_run, args=(job, names, [f"{base}/ig/media/{n}" for n in names], caption), daemon=True).start()
    return jsonify({"ok": True, "job": job})


@app.route("/ig/job/<job>")
def ig_job(job):
    if re.fullmatch(r"[0-9a-f]{32}", job):
        try:
            with open(os.path.join(IG_DIR, job + ".json")) as fh:
                return jsonify(json.load(fh))
        except OSError:
            pass
    return jsonify({"done": True, "ok": False, "error": "El servidor se reinició. Revisá tu perfil antes de reintentar: puede haberse publicado."})


if __name__ == "__main__":
    app.run(debug=True)
