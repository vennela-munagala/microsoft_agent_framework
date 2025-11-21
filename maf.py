import asyncio
import os
from psycopg2.extras import RealDictCursor
from typing import Annotated
from pydantic import Field
from dotenv import load_dotenv
import psycopg2
import pandas as pd
from agent_framework.azure import  AzureOpenAIChatClient
from langchain_openai import AzureOpenAIEmbeddings
# from semantic_kernel.connectors.ai.open_ai import OpenAITextEmbedding
import json
 
load_dotenv()
 
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT_CHAT")
AZURE_API_VERSION=os.getenv("AZURE_OPENAI_API_VERSION")
 
embeddings= AzureOpenAIEmbeddings(
    model="text-embedding-3-large",
    api_key=AZURE_API_KEY,
    api_version="2025-01-01-preview",
    azure_endpoint=AZURE_ENDPOINT,)
 
with open("input.json", "r") as f:
    db_schema = json.load(f)
 
schema_text = json.dumps(db_schema, indent=2)
 
 
def execute_query(query: str) :
    """ Run a SQL query against the PostgreSQL database and return the results. """
    CONNECTION_STRING=os.getenv("PG_CONNECTION_STRING")
    conn=psycopg2.connect(CONNECTION_STRING)
    cur=conn.cursor(cursor_factory=RealDictCursor)
    cur.execute(query)
    data = cur.fetchall()
    cur.close()
    conn.close()
    return data
 
def preview_table(table_name, limit=10):
    # print("called preview table")
    try:
        # Validate input
        if not isinstance(table_name, str) or table_name.strip() == "":
            return "Invalid table name."

        data = execute_query(f"SELECT * FROM {table_name} ORDER BY RANDOM() LIMIT {limit};")
        if not data:
            return f"No data found in {table_name}."
        df = pd.DataFrame(data)
        return df.head().to_markdown(index=False)
    except psycopg2.Error as e:
        # PostgreSQL-specific errors
        return f"Database error: {str(e)}"
    except Exception as e:
        # Any other unexpected error
        return f"Error while previewing table '{table_name}': {str(e)}"

def retrieve_fewshot(user_query):
    single_vector = embeddings.embed_query(user_query)  # list of floats
    embedding_str = "[" + ",".join(map(str, single_vector)) + "]"
 
    conn = psycopg2.connect(os.getenv("PG_CONNECTION_STRING"))
    try:
        with conn.cursor() as cur:
            sql = """
            SELECT sql_example
            FROM (
                SELECT sql_example, embedding FROM activities_rag_embeddings
                UNION ALL
                SELECT sql_example, embedding FROM finance_rag_embeddings
                UNION ALL
                SELECT sql_example, embedding FROM module_milestones_rag_embeddings
                UNION ALL
                SELECT sql_example, embedding FROM project_milestones_rag_embeddings
                UNION ALL
                SELECT sql_example, embedding FROM projects_rag_embeddings
            ) AS combined
            ORDER BY combined.embedding <-> (%s)::vector
            LIMIT 3;
            """
            cur.execute(sql, (embedding_str,))
            rows = cur.fetchall()
    finally:
        conn.close()
    return [r[0] for r in rows]
 
 
async def query_projects(question: Annotated[str,Field(description="The question to be answered using the projects data.")]) -> str:
    """ generates sql query and retreives data from projects table """
    print("called projects tool")
    data = preview_table("projects")
    print("generating sql")
    prompt = f"""
    You are a strict SQL expert generating queries for a PostgreSQL database.
    Table name: projects
    Example rows and columns:
    {data}
    below mentioned is the database schema in json format:
    {schema_text} go through it carefullay to understand the column names and their data types. for this project agent check only projects table schema.
    User question:
    {question}
    Write ONE valid SQL SELECT query using ONLY these columns.
     Do NOT invent or assume any column not in the list.  Do NOT use 'project_name' if only 'name' exists.  Do NOT use aliases or table prefixes unless necessary.  Always use correct column names from the schema above.
    Output ONLY the SQL query, nothing else.
    strictly dont write ('''sql) before and after the query , only give sql query
    this is a example Generated SQL:
        ```sql
        SELECT name
        project_code,
        FROM projects ```
    strictly donot give output like above example, only give sql query without any extra text especially do not give ('''sql) before and after the query.
    """
    response_query = await agent.run(prompt)
    print(response_query.text)
    try:
        print("fetching from database")
        result_data = execute_query(response_query.text)

    except Exception as e:
        print(f"SQL Execution Error: {e}")
        return {"summary": f"Error: {e}"}
    result_data_str=str(result_data)
    prompt_answer = f"""
    summarize the following sql query result data concisely : {result_data_str}
    """
    response_answer =await agent.run(prompt_answer)
    return response_answer.text

async def query_project_milestones(question: Annotated[str,Field(description="The question to be answered using the projects data.")]) -> str:
    """ generates sql query and retreives data from project_milestones table """
    print("called projects milestones tool")
    data = preview_table("project_milestones")
    print("generating sql")
    prompt = f"""
    You are a strict SQL expert generating queries for a PostgreSQL database.
    Table name: project_milestones
    Example rows and columns:
    {data}
    below mentioned is the database schema in json format:
    {schema_text} go through it carefullay to understand the column names and their data types. for this project agent check only projects table schema.
    User question:
    {question}
    Write ONE valid SQL SELECT query using ONLY these columns.
     Do NOT invent or assume any column not in the list.  Do NOT use 'project_name' if only 'name' exists.  Do NOT use aliases or table prefixes unless necessary.  Always use correct column names from the schema above.
    Output ONLY the SQL query, nothing else.
    strictly dont write ('''sql) before and after the query , only give sql query
    this is a example Generated SQL:
        ```sql
        SELECT name
        project_code,
        FROM projects ```
    strictly donot give output like above example, only give sql query without any extra text especially do not give ('''sql) before and after the query.
    """
    response_query = await agent.run(prompt)
    print(response_query.text)
    try:
        print("fetching from database")
        result_data = execute_query(response_query.text)

    except Exception as e:
        print(f"SQL Execution Error: {e}")
        return {"summary": f"Error: {e}"}
    result_data_str=str(result_data)
    prompt_answer = f"""
    summarize the following sql query result data concisely : {result_data_str}
    """
    response_answer =await agent.run(prompt_answer)
    return response_answer.text

async def query_module_milestones(question: Annotated[str,Field(description="The question to be answered using the projects data.")]) -> str:
     """ generates sql query and retreives data from module_milestones table """
     print("called module milestones tool")
     data = preview_table("module_milestones")
     print("generating sql")
     prompt = f"""
     You are a strict SQL expert generating queries for a PostgreSQL database.
     Table name: module_milestones
     Example rows and columns:
     {data}
     below mentioned is the database schema in json format:
     {schema_text} go through it carefullay to understand the column names and their data types. for this project agent check only projects table schema.
     User question:
     {question}
     Write ONE valid SQL SELECT query using ONLY these columns.
      Do NOT invent or assume any column not in the list.  Do NOT use 'project_name' if only 'name' exists.  Do NOT use aliases or table prefixes unless necessary.  Always use correct column names from the schema above.
     Output ONLY the SQL query, nothing else.
     strictly dont write ('''sql) before and after the query , only give sql query
     this is a example Generated SQL:
         ```sql
         SELECT name
         project_code,
         FROM projects ```
     strictly donot give output like above example, only give sql query without any extra text especially do not give ('''sql) before and after the query.
     """
     response_query = await agent.run(prompt)
     print(response_query.text)
     try:
         print("fetching from database")
         result_data = execute_query(response_query.text)
 
     except Exception as e:
         print(f"SQL Execution Error: {e}")
         return {"summary": f"Error: {e}"}
     result_data_str=str(result_data)
     prompt_answer = f"""
     summarize the following sql query result data concisely : {result_data_str}
     """
     response_answer =await agent.run(prompt_answer)
     return response_answer.text

async def query_activities(question: Annotated[str,Field(description="The question to be answered using the projects data.")]) -> str:
    """ generates sql query and retreives data from activities table """
    print("called activities tool")
    data = preview_table("module_milestones")
    print("generating sql")
    prompt = f"""
    You are a strict SQL expert generating queries for a PostgreSQL database.
    Table name: activities
    Example rows and columns:
    {data}
    below mentioned is the database schema in json format:
    {schema_text} go through it carefullay to understand the column names and their data types. for this project agent check only projects table schema.
    User question:
    {question}
    Write ONE valid SQL SELECT query using ONLY these columns.
     Do NOT invent or assume any column not in the list.  Do NOT use 'project_name' if only 'name' exists.  Do NOT use aliases or table prefixes unless necessary.  Always use correct column names from the schema above.
    Output ONLY the SQL query, nothing else.
    strictly dont write ('''sql) before and after the query , only give sql query
    this is a example Generated SQL:
        ```sql
        SELECT name
        project_code,
        FROM projects ```
    strictly donot give output like above example, only give sql query without any extra text especially do not give ('''sql) before and after the query.
    """
    response_query = await agent.run(prompt)
    print(response_query.text)
    try:
        print("fetching from database")
        result_data = execute_query(response_query.text)

    except Exception as e:
        print(f"SQL Execution Error: {e}")
        return {"summary": f"Error: {e}"}
    result_data_str=str(result_data)
    prompt_answer = f"""
    summarize the following sql query result data concisely : {result_data_str}
    """
    response_answer =await agent.run(prompt_answer)
    return response_answer.text

async def query_finance(question: Annotated[str,Field(description="The question to be answered using the projects data.")]) -> str:
    """ generates sql query and retreives data from finance table """
    print("called finance tool")
    data = preview_table("finance")
    print("generating sql")
    prompt = f"""
    You are a strict SQL expert generating queries for a PostgreSQL database.
    Table name: finance
    Example rows and columns:
    {data}
    below mentioned is the database schema in json format:
    {schema_text} go through it carefullay to understand the column names and their data types. for this project agent check only projects table schema.
    User question:
    {question}
    Write ONE valid SQL SELECT query using ONLY these columns.
     Do NOT invent or assume any column not in the list.  Do NOT use 'project_name' if only 'name' exists.  Do NOT use aliases or table prefixes unless necessary.  Always use correct column names from the schema above.
    Output ONLY the SQL query, nothing else.
    strictly dont write ('''sql) before and after the query , only give sql query
    this is a example Generated SQL:
        ```sql
        SELECT name
        project_code,
        FROM projects ```
    strictly donot give output like above example, only give sql query without any extra text especially do not give ('''sql) before and after the query.
    """
    response_query = await agent.run(prompt)
    print(response_query.text)
    try:
        print("fetching from database")
        result_data = execute_query(response_query.text)

    except Exception as e:
        print(f"SQL Execution Error: {e}")
        return {"summary": f"Error: {e}"}
    result_data_str=str(result_data)
    prompt_answer = f"""
    summarize the following sql query result data concisely : {result_data_str}
    """
    response_answer =await agent.run(prompt_answer)
    return response_answer.text

project_preview = preview_table("projects")
finance_preview = preview_table("finance")
project_milestones_preview = preview_table("project_milestones")
module_milestones_preview = preview_table("module_milestones")
activities_preview = preview_table("activities")


supervisor_prompt = f"""
"you are a supervisor agent managing 5 agents : project_agent, finance_agent, project_milestones_agent, module_milestones_agent, activities_agent."
        "It can query and combine data from the following tables:"
        "understand the schema and relationships between these tables."
        "observe the column names and content inside each rows to understand how the information is written in each table and decide which agent is best suited to answer the user's question."
        f"projects table with sample data: {project_preview}."
        f"finance table with sample data: {finance_preview}."
        f"activities table with sample data: {activities_preview}."
        f"project_milestones table with sample data: {project_milestones_preview}."
        f"module_milestones table with sample data: {module_milestones_preview}."
        "For project-related queries, use project_agent."
        "for project_milestones related queries, use project_milestones_agent."
        "for module_milestones related queries, use module_milestones_agent."
        "for activities related queries, use activities_agent."
        "For finance-related queries, use finance_agent."
       
        "you first step is to breakdown the user's question into sub tasks. and analyze which agent is best suited to answer each sub task."
        "then create a plan to delegate the sub tasks to the respective agents."
        "if the returned summary from the agent is empty or not relevant to the user's question, use another agent get useful information from that agent then again run the first agent to get the final summary."
        "only project code is present in project milestones table, module milestones table and activities table, but when the user asks question with project name, use the project agent to get the project code first."
        "some useful information about the finance table is below:"
        "Financial Data Structure & Interpretation"
        "R&D Costs: Located in columns DEFGHI&J. Column I is primary for R&D cost; J and beyond for remaining costs. Avoid mixing with NPV or PK revenue unless specified."
        "Net Present Value (NPV): Column O shows project value in today's dollars. Use for overall project valuation."
        "Expected NPV: Column P factors in risk adjustments. Use for conservative financial estimates."
        "Peak Year Revenue: Column Q indicates the highest revenue year. Useful for revenue projections."
        "Base Case Revenue: Columns UV and WX hold risk-adjusted and non-risk-adjusted revenue. Report year-by-year unless aggregate is requested."
        "Base Case Revenue: Columns UV and WX hold risk-adjusted and non-risk-adjusted revenue. Report year-by-year unless aggregate is requested."
        "Early vs. Late Costs: Early = lead generation/optimization; Late = clinical studies/safety. Both are risk-adjusted."
        "Forecasting (EAC vs. ETC):"
        "EAC = Actuals + Forecast"
        "ETC = Forecast only"
        "Actual Spend = EAC - ETC"
       
    )

"""
    
agent =  AzureOpenAIChatClient(
        deployment_name=AZURE_DEPLOYMENT,
        api_key=AZURE_API_KEY,
        endpoint=AZURE_ENDPOINT,
    ).create_agent(
        name="projects_agent",
        instructions="You are a helpful assistant.",
        tools=[ query_projects, query_project_milestones, query_module_milestones, query_activities, query_finance]
    )

   
async def main():
    thread=agent.get_new_thread()
    while True:
        user_query=input("You :").strip()
        if user_query.lower() in ["quit","end","exit"]:
            break
        response=await agent.run(user_query, thread=thread)
        print("Agent:", response.text,"\n")
 
   
 
if __name__ == "__main__":
    asyncio.run(main())
 