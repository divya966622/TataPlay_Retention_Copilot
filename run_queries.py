
import pandas as pd
import sqlite3

# Step 1: Connect to database

conn = sqlite3.connect("data/tataplay.db")


# Step 2: Read SQL file

file = open("sql/queries.sql", "r")

sql_text = file.read()

file.close()


# Step 3: Separate four SQL queries

queries = sql_text.split(";")

# Step 4: Run each query

for i in range(len(queries)):
    query = queries[i].strip()

    if query:
        print("\nQUERY", i + 1)
        result = pd.read_sql_query(query, conn)
        print(result)

        if i == 2:
            print("\nRANK = 1 COUNT BY CITY")

            top_rank = result[result["rank_value"] == 1]

            print(top_rank.groupby("city")["subscriber_id"].count())

            print("\nKOLKATA FIRST FOUR ROWS")

            kolkata = result[result["city"] == "Kolkata"]

            print(kolkata.head(4))