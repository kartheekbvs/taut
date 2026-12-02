from supabase import Client , create_client
from dotenv import load_dotenv
import os
load_dotenv()
base_url = os.getenv("db_url")
api_key = os.getenv("db_api")
sup : Client = create_client(base_url , api_key)