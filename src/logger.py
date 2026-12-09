
import logging
import os
from datetime import datetime


# --------------------------------------------------
# 1. CREATE LOG DIRECTORY
# --------------------------------------------------

LOG_DIR = os.path.join(os.getcwd(), "logs")

os.makedirs(LOG_DIR, exist_ok=True)


# --------------------------------------------------
# 2. CREATE TIMESTAMPED LOG FILE
# --------------------------------------------------

LOG_FILE = f"{datetime.now().strftime('%m_%d_%Y_%H_%M_%S')}.log"

LOG_FILE_PATH = os.path.join(LOG_DIR, LOG_FILE)


# --------------------------------------------------
# 3. CONFIGURE LOGGING
# --------------------------------------------------

logging.basicConfig(

    level=logging.INFO,

    format=("[ %(asctime)s ] %(lineno)d " "%(name)s - %(levelname)s - %(message)s"),

    handlers=[logging.FileHandler(LOG_FILE_PATH, encoding="utf-8"),
              logging.StreamHandler()
            ],
    force=True

)
