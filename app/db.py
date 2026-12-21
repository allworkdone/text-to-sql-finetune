"""Database, schema and prompt shared by the demo app.

Must stay identical to the notebook's Step 1 / Step 2 (the model was trained on this exact prompt).
tests/check_sync.py fails if they drift.
"""
import datetime
import random
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).with_name("restaurants.db")

CITIES = ['Kolkata', 'Bengaluru', 'Pune', 'Hyderabad']
NAMES = ['Spice Route', 'Biryani House', 'Tandoor Tales', 'Dosa Corner', 'Momo Magic', 'Curry Leaf',
         'Kebab Factory', 'Chai Point Cafe', 'Pizza Hub', 'Thali Express', 'Rolls King', 'Sushi Bay']
PLATFORMS = ['Zomato', 'Swiggy', 'Dine-in']
START = datetime.date(2026, 1, 1)

SCHEMA = """Tables:
restaurants(id INTEGER, name TEXT, city TEXT)
orders(id INTEGER, restaurant_id INTEGER -> restaurants.id, order_date TEXT 'YYYY-MM-DD', platform TEXT 'Zomato'|'Swiggy'|'Dine-in', amount REAL rupees)
All orders are from 2026."""

SYSTEM = f"You write SQLite queries for a restaurant analytics database.\n{SCHEMA}\nReply with only the SQL query, nothing else."


def build(path=DB_PATH):
    """Same seed and same calls as the notebook, so the data is identical."""
    random.seed(42)
    con = sqlite3.connect(path)
    con.executescript("""
    DROP TABLE IF EXISTS orders; DROP TABLE IF EXISTS restaurants;
    CREATE TABLE restaurants (id INTEGER PRIMARY KEY, name TEXT, city TEXT);
    CREATE TABLE orders (id INTEGER PRIMARY KEY, restaurant_id INTEGER, order_date TEXT, platform TEXT, amount REAL);
    """)
    for i, n in enumerate(NAMES, 1):
        con.execute('INSERT INTO restaurants VALUES (?, ?, ?)', (i, n, CITIES[i % 4]))
    for _ in range(4000):
        day = START + datetime.timedelta(days=random.randrange(181))
        con.execute('INSERT INTO orders (restaurant_id, order_date, platform, amount) VALUES (?, ?, ?, ?)',
                    (random.randint(1, 12), day.isoformat(), random.choice(PLATFORMS), round(random.uniform(150, 2500), 2)))
    con.commit()
    con.close()


def connect_readonly():
    """The model writes the SQL, so the demo can only read: a bad or hostile query cannot change data."""
    if not DB_PATH.exists():
        build()
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, check_same_thread=False)


def clean(text):
    """Keep the first SQL statement; drop ```sql fences and chatter. Same as the notebook."""
    text = text.strip()
    if '```' in text:
        text = text.split('```')[1].removeprefix('sql').strip()
    return text.split(';')[0].strip() + ';'
