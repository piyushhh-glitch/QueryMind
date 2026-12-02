
import os

from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from langchain_community.utilities import SQLDatabase

load_dotenv()

# Database credentials
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_PORT = int(os.getenv("DB_PORT", "3306"))
DB_NAME = os.getenv("DB_NAME")

# Validate environment variables
required = {
    "DB_USER": DB_USER,
    "DB_PASSWORD": DB_PASSWORD,
    "DB_NAME": DB_NAME
}

missing = [key for key, value in required.items() if not value]

if missing:
    raise ValueError(f"Missing environment variables: {', '.join(missing)}")

# Database connection
connection_url = URL.create(
    drivername="mysql+pymysql",
    username=DB_USER,
    password=DB_PASSWORD,
    host=DB_HOST,
    port=DB_PORT,
    database=DB_NAME
)

engine = create_engine(
    connection_url,
    pool_pre_ping=True
)

# LangChain SQL Database
db = SQLDatabase(
    engine,
    sample_rows_in_table_info=0,
    ignore_tables=["_demodb_import"]
)

# Retrieve database schema
def get_schema():
    return db.get_table_info()

# Execute SQL queries
def run_query(query):

    print(f"Query being executed: {query}")

    with engine.begin() as connection:
        result = connection.execute(text(query))

        if result.returns_rows:
            return result.fetchall()

        return {
            "rows_affected": result.rowcount,
            "status": "committed"
        }

# Test database connection
def test_connection():

    with engine.connect() as connection:
        connection.execute(text("SELECT 1"))

    return "Database connected successfully!"
