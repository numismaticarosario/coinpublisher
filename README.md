# Coin Publisher NR

Publica monedas en Mercado Libre por API: datos de Numista (por N#) o por captura,
datos de expertise, atributos de ML, fotos del lote con quitar fondo, y alta directa.

## Variables de entorno (Render → Environment)

| Variable | Qué es |
|---|---|
| `OPENAI_API_KEY` | Ya existente: lectura por captura |
| `NUMISTA_API_KEY` | Clave de la API de Numista |
| `ML_CLIENT_ID` | App ID de la aplicación de Mercado Libre |
| `ML_CLIENT_SECRET` | Secret Key de la aplicación de Mercado Libre |
| `ML_REDIRECT_URI` | `https://coinpublisher.onrender.com/ml/callback` |
| `APP_PASSWORD` | Contraseña para entrar a la app (el usuario puede ser cualquiera) |

## Start command (Render → Settings)

    gunicorn app:app --timeout 120

## Archivos

- `app.py` — servidor (Numista, captura, Mercado Libre, quitar fondo)
- `bgremove.py` — recorte de la moneda sobre fondo blanco
- `templates/index.html` — pantalla
- `static/logo_nr.png` — logo
