from dotenv import load_dotenv
load_dotenv()

import os
import atexit
import subprocess
import sys

from flask import Flask
from flask_mail import Mail
from werkzeug.middleware.proxy_fix import ProxyFix

# Allow insecure transport only during development (Amendment 6)
if os.getenv("FLASK_ENV", "").strip().lower() == "development":
    os.environ["OAUTHLIB_INSECURE_TRANSPORT"] = "1"
os.environ["OAUTHLIB_RELAX_TOKEN_SCOPE"] = "1"

from research.src.auth import (
    db,
    login_manager,
    create_google_blueprint
)
from research.src.intent_classifier import classify_intent
from services.ai_service import (
    chatModel,
    classifierModel,
    retriever,
    is_prompt_injection,
    detect_medical_emergency,
    apply_input_guardrails,
    apply_output_guardrails,
    NON_MEDICAL_REFUSAL,
    build_prompt,
    build_system_prompt
)
from routes import register_routes

# ─────────────────────────────────────────────────────────────
# Flask App Factory / Setup
# ─────────────────────────────────────────────────────────────

app = Flask(__name__)

app.config["MAIL_SERVER"]        = "smtp.gmail.com"
app.config["MAIL_PORT"]          = 587
app.config["MAIL_USE_TLS"]       = True
app.config["MAIL_USE_SSL"]       = False
app.config["MAIL_USERNAME"]      = os.getenv("MAIL_USERNAME", "").strip().strip('"').strip("'")
app.config["MAIL_PASSWORD"]      = os.getenv("MAIL_PASSWORD", "")
app.config["MAIL_DEFAULT_SENDER"] = (os.getenv("MAIL_DEFAULT_SENDER") or os.getenv("MAIL_USERNAME") or "").strip().strip('"').strip("'")

mail = Mail(app)

app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)

secret_key = os.getenv("SECRET_KEY")
if not secret_key:
    if os.getenv("FLASK_ENV", "").strip().lower() == "development":
        secret_key = "dev-insecure-secret-key-do-not-use-in-production"
    else:
        raise RuntimeError(
            "CRITICAL SECURITY CONFIGURATION ERROR: SECRET_KEY environment variable is not set. "
            "A cryptographically strong SECRET_KEY is required in production."
        )
app.secret_key = secret_key

if os.getenv("SERVER_NAME"):
    app.config["SERVER_NAME"] = os.getenv("SERVER_NAME")

db_url = os.getenv("DATABASE_URL", "sqlite:///users.db")
if db_url.startswith("postgres://"):
    db_url = db_url.replace("postgres://", "postgresql+psycopg2://", 1)
elif db_url.startswith("postgresql://") and not db_url.startswith("postgresql+"):
    db_url = db_url.replace("postgresql://", "postgresql+psycopg2://", 1)

app.config["SQLALCHEMY_DATABASE_URI"]        = db_url
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

engine_options = {
    "pool_pre_ping": True,
}
if db_url == "sqlite:///:memory:":
    from sqlalchemy.pool import StaticPool
    engine_options = {
        "poolclass": StaticPool,
        "connect_args": {"check_same_thread": False},
    }
elif not db_url.startswith("sqlite"):
    engine_options["pool_recycle"] = 280
    engine_options["pool_timeout"] = 20

app.config["SQLALCHEMY_ENGINE_OPTIONS"] = engine_options

# Initialize extensions
db.init_app(app)
login_manager.init_app(app)
login_manager.login_view = "login"

with app.app_context():
    try:
        db.create_all()
        from scripts.migrate_db import run_migrations
        run_migrations()
    except Exception as e:
        app.logger.warning(f"Database schema auto-migration notice: {e}")

@app.errorhandler(500)
def handle_internal_server_error(e):
    try:
        db.session.rollback()
    except Exception:
        pass
    app.logger.error(f"Internal server error handled: {e}", exc_info=True)
    return "The service is temporarily recovering from a database or connection timeout. Please refresh in a moment.", 500

# Register Blueprints
google_bp = create_google_blueprint()
app.register_blueprint(google_bp, url_prefix="/login")
register_routes(app)

# ─────────────────────────────────────────────────────────────
# Local Application Execution
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Local startup: Launching LiveKit agent worker in background...")
    try:
        proc = subprocess.Popen([sys.executable, "voice_worker.py", "dev"])
        @atexit.register
        def cleanup_worker():
            print("Local shutdown: Terminating LiveKit agent worker...")
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    except Exception as e:
        print(f"Failed to start local voice worker: {e}")

    app.run(host="localhost", port=5050, debug=True)