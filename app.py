import os
from backend.src.main import create_app
from backend.src.config import get_config

# Get the application configuration
config = get_config()

# Create the Flask app instance
app = create_app()

if __name__ == '__main__':
    # Run the app
    app.run(
        host=config.host,
        port=config.port,
        debug=config.debug
    )

