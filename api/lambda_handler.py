"""AWS Lambda entry point. Kept out of main.py because Vercel treats a top-level
`handler` in the entrypoint as its own request handler."""
from mangum import Mangum

from main import app

handler = Mangum(app)
