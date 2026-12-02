
import os
import uuid
import csv
import json

from pathlib import Path
from typing import TypedDict, Optional

import sqlglot
from sqlglot import exp
import networkx as nx

from sqlalchemy import inspect, text
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import interrupt, Command

from fastmcp import FastMCP

from database import (
    engine,
    db,
    get_schema as get_database_schema,
    run_query
)

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing from .env")

llm = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=GROQ_API_KEY
)

mcp = FastMCP("QueryMind")

EXPORT_DIR = Path("exports")
EXPORT_DIR.mkdir(exist_ok=True)


def write_sql_query(llm):

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are an expert SQL query generator.
        Generate only valid MySQL SQL queries.
        Do not include explanations or markdown.
        """),
        ("human", """
        Database Schema:
        {schema}

        User Question:
        {question}

        SQL Query:
        """)
    ])

    return prompt | llm | StrOutputParser()


sql_chain = write_sql_query(llm)


def validate_sql(query):

    try:
        parsed = sqlglot.parse(query, read="mysql")

        if len(parsed) != 1:
            return {
                "valid": False,
                "operation": None,
                "message": "Only one SQL statement is allowed."
            }

        statement = parsed[0]

        if isinstance(statement, exp.Select):
            operation = "SELECT"
        elif isinstance(statement, exp.Insert):
            operation = "INSERT"
        elif isinstance(statement, exp.Update):
            operation = "UPDATE"
        elif isinstance(statement, exp.Delete):
            operation = "DELETE"
        elif isinstance(statement, exp.Alter):
            operation = "ALTER"
        elif isinstance(statement, exp.Drop):
            operation = "DROP"
        elif isinstance(statement, exp.Create):
            operation = "CREATE"
        else:
            return {
                "valid": False,
                "operation": None,
                "message": "Unsupported SQL operation."
            }

        return {
            "valid": True,
            "operation": operation,
            "message": f"{operation} query validated."
        }

    except Exception as e:
        return {
            "valid": False,
            "operation": None,
            "message": str(e)
        }


def check_approval(operation):
    return operation != "SELECT"


def prepare_sql(query):

    validation = validate_sql(query)

    if not validation["valid"]:
        return {
            "status": "rejected",
            "query": query,
            "message": validation["message"]
        }

    operation = validation["operation"]
    approval_required = check_approval(operation)

    if approval_required:
        return {
            "status": "approval_required",
            "query": query,
            "operation": operation,
            "message": "Human approval required."
        }

    return {
        "status": "ready",
        "query": query,
        "operation": operation,
        "message": "Query is ready for execution."
    }


class AgentState(TypedDict):
    question: str
    schema: str
    sql_query: str
    operation: Optional[str]
    status: str
    approval_required: bool
    result: Optional[str]
    answer: Optional[str]
    error: Optional[str]
    retry_count: int
    max_retries: int


def response_chain(llm):

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are a helpful database assistant.
        Answer using only the SQL query results.
        Keep the answer simple and clear.
        If results are empty, say no records were found.
        Do not make up information.
        """),
        ("human", """
        User Question: {question}
        SQL Query: {sql_query}
        SQL Results: {result}

        Provide a natural language answer.
        """)
    ])

    return prompt | llm | StrOutputParser()


answer_chain = response_chain(llm)


def response_node(state: AgentState):

    answer = answer_chain.invoke({
        "question": state["question"],
        "sql_query": state["sql_query"],
        "result": state["result"]
    })

    return {"answer": answer}


def generate_sql_node(state: AgentState):

    response = sql_chain.invoke({
        "schema": state["schema"],
        "question": state["question"]
    })

    return {"sql_query": response.strip()}


def validate_sql_node(state: AgentState):

    decision = prepare_sql(state["sql_query"])

    return {
        "operation": decision.get("operation"),
        "status": decision["status"],
        "approval_required": decision["status"] == "approval_required",
        "error": decision.get("message") if decision["status"] == "rejected" else None
    }


def approval_node(state: AgentState):

    decision = interrupt({
        "message": "Human approval required",
        "operation": state["operation"],
        "sql_query": state["sql_query"]
    })

    if decision == "approve":
        return {"status": "approved"}

    return {"status": "rejected"}


def execute_node(state: AgentState):

    if state["approval_required"] and state["status"] != "approved":
        return {
            "status": "rejected",
            "result": None,
            "error": "Execution blocked: approval missing."
        }

    try:
        result = run_query(state["sql_query"])

        return {
            "result": str(result),
            "status": "completed",
            "error": None
        }

    except Exception as e:
        return {
            "result": None,
            "status": "error",
            "error": str(e)
        }


def reject_node(state: AgentState):
    return {"status": "rejected"}


def correct_sql_query(llm):

    prompt = ChatPromptTemplate.from_messages([
        ("system", """
        You are an expert MySQL query correction assistant.
        Fix the failed SQL query using the supplied schema and error.
        Do not change the user's original intention.
        Return only corrected MySQL SQL without explanations or markdown.
        """),
        ("human", """
        Database Schema:
        {schema}

        User Question:
        {question}

        Failed SQL Query:
        {sql_query}

        Database Error:
        {error}

        Corrected SQL Query:
        """)
    ])

    return prompt | llm | StrOutputParser()


correction_chain = correct_sql_query(llm)


def correction_node(state: AgentState):

    corrected_sql = correction_chain.invoke({
        "schema": state["schema"],
        "question": state["question"],
        "sql_query": state["sql_query"],
        "error": state["error"]
    })

    return {
        "sql_query": corrected_sql.strip(),
        "retry_count": state["retry_count"] + 1,
        "status": "retry"
    }


def route_after_validation(state: AgentState):

    if state["status"] == "rejected":
        return "reject"

    if state["approval_required"]:
        return "approval"

    return "execute"


def route_after_approval(state: AgentState):

    if state["status"] == "approved":
        return "execute"

    return "reject"


def route_after_execution(state: AgentState):

    if state["status"] == "completed":
        return "response"

    if state["status"] == "error":
        if state["retry_count"] < state["max_retries"]:
            return "correct"

    return "reject"


graph = StateGraph(AgentState)

graph.add_node("generate_sql", generate_sql_node)
graph.add_node("validate_sql", validate_sql_node)
graph.add_node("execute", execute_node)
graph.add_node("approval", approval_node)
graph.add_node("reject", reject_node)
graph.add_node("response", response_node)
graph.add_node("correct", correction_node)

graph.add_edge(START, "generate_sql")
graph.add_edge("generate_sql", "validate_sql")

graph.add_conditional_edges(
    "validate_sql",
    route_after_validation,
    {
        "execute": "execute",
        "approval": "approval",
        "reject": "reject"
    }
)

graph.add_conditional_edges(
    "approval",
    route_after_approval,
    {
        "execute": "execute",
        "reject": "reject"
    }
)

graph.add_conditional_edges(
    "execute",
    route_after_execution,
    {
        "response": "response",
        "correct": "correct",
        "reject": "reject"
    }
)

graph.add_edge("correct", "validate_sql")
graph.add_edge("response", END)
graph.add_edge("reject", END)

memory = MemorySaver()
app = graph.compile(checkpointer=memory)


inspector = inspect(engine)


def get_database_relationships():

    relationships = []

    for table in inspector.get_table_names():

        foreign_keys = inspector.get_foreign_keys(table)

        for fk in foreign_keys:
            relationships.append({
                "constraint": fk["name"],
                "source_table": table,
                "source_columns": fk["constrained_columns"],
                "target_table": fk["referred_table"],
                "target_columns": fk["referred_columns"]
            })

    return relationships


relationships = get_database_relationships()

schema_graph = nx.Graph()

for relation in relationships:

    source = relation["source_table"].lower()
    target = relation["target_table"].lower()

    schema_graph.add_edge(
        source,
        target,
        source_columns=relation["source_columns"],
        target_columns=relation["target_columns"],
        constraint=relation["constraint"]
    )


def find_join_path(source_table, target_table):

    source_table = source_table.lower()
    target_table = target_table.lower()

    if source_table not in schema_graph:
        return "Source table not found."

    if target_table not in schema_graph:
        return "Target table not found."

    try:
        return nx.shortest_path(
            schema_graph,
            source=source_table,
            target=target_table
        )

    except nx.NetworkXNoPath:
        return "No relationship path found."


def get_join_conditions(source_table, target_table):

    path = find_join_path(source_table, target_table)

    if isinstance(path, str):
        return path

    conditions = []

    for i in range(len(path) - 1):

        source = path[i]
        target = path[i + 1]

        edge_data = schema_graph.get_edge_data(source, target)

        conditions.append({
            "source_table": source,
            "target_table": target,
            "source_columns": edge_data["source_columns"],
            "target_columns": edge_data["target_columns"]
        })

    return conditions


def validate_export_query(query):

    try:
        parsed = sqlglot.parse(query, read="mysql")

        return (
            len(parsed) == 1
            and isinstance(parsed[0], exp.Select)
        )

    except Exception:
        return False


def export_to_csv(query):

    try:
        if not validate_export_query(query):
            return {"error": "Only one SELECT query is allowed."}

        with engine.connect() as connection:
            result = connection.execute(text(query))
            rows = result.fetchall()
            columns = result.keys()

        filename = f"{uuid.uuid4().hex}.csv"
        filepath = EXPORT_DIR / filename

        with open(filepath, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(rows)

        return {
            "status": "success",
            "file": str(filepath),
            "rows_exported": len(rows)
        }

    except Exception as e:
        return {"error": str(e)}


def export_to_json(query):

    try:
        if not validate_export_query(query):
            return {"error": "Only one SELECT query is allowed."}

        with engine.connect() as connection:
            result = connection.execute(text(query))
            rows = result.fetchall()
            columns = result.keys()

        data = [
            dict(zip(columns, row))
            for row in rows
        ]

        filename = f"{uuid.uuid4().hex}.json"
        filepath = EXPORT_DIR / filename

        with open(filepath, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=4, default=str)

        return {
            "status": "success",
            "file": str(filepath),
            "rows_exported": len(data)
        }

    except Exception as e:
        return {"error": str(e)}


@mcp.tool()
def get_tables() -> list:
    """Get all available database tables."""
    return db.get_usable_table_names()


@mcp.tool()
def get_schema() -> str:
    """Retrieve the complete database schema."""
    return get_database_schema()


@mcp.tool()
def generate_sql(question: str) -> str:
    """Generate a MySQL query from a natural language question."""

    return sql_chain.invoke({
        "schema": get_database_schema(),
        "question": question
    }).strip()


@mcp.tool()
def validate_sql_query(query: str) -> dict:
    """Validate SQL syntax and classify its operation."""
    return validate_sql(query)


@mcp.tool()
def execute_sql(query: str, approved: bool = False) -> dict:
    """Execute a SQL query with a basic approval check."""

    validation = validate_sql(query)

    if not validation["valid"]:
        return {
            "status": "rejected",
            "message": validation["message"]
        }

    operation = validation["operation"]

    if check_approval(operation) and not approved:
        return {
            "status": "approval_required",
            "operation": operation,
            "query": query
        }

    try:
        result = run_query(query)

        return {
            "status": "completed",
            "result": str(result)
        }

    except Exception as e:
        return {
            "status": "error",
            "error": str(e)
        }


@mcp.tool()
def get_sample_data(table_name: str) -> list:
    """Retrieve the first five records from a database table."""

    allowed_tables = db.get_usable_table_names()

    if table_name not in allowed_tables:
        return []

    result = run_query(
        f"SELECT * FROM `{table_name}` LIMIT 5"
    )

    return [list(row) for row in result]


@mcp.tool()
def ask_database(question: str) -> dict:
    """Run the complete LangGraph SQL agent."""

    thread_id = str(uuid.uuid4())

    initial_state = {
        "question": question,
        "schema": get_database_schema(),
        "sql_query": "",
        "operation": None,
        "status": "pending",
        "approval_required": False,
        "result": None,
        "answer": None,
        "error": None,
        "retry_count": 0,
        "max_retries": 2
    }

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    result = app.invoke(initial_state, config=config)

    if result.get("__interrupt__"):
        return {
            "status": "approval_required",
            "thread_id": thread_id,
            "approval_request": result["__interrupt__"][0].value
        }

    return {
        "status": result["status"],
        "sql_query": result.get("sql_query"),
        "answer": result.get("answer"),
        "retry_count": result.get("retry_count")
    }


@mcp.tool()
def approve_database(thread_id: str, decision: str) -> dict:
    """Approve or reject a pending database operation."""

    if decision not in ["approve", "reject"]:
        return {
            "status": "error",
            "message": "Decision must be approve or reject."
        }

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    try:
        result = app.invoke(
            Command(resume=decision),
            config=config
        )

        return {
            "status": result["status"],
            "sql_query": result.get("sql_query"),
            "answer": result.get("answer")
        }

    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }


@mcp.tool()
def get_relationships() -> list:
    """Retrieve all foreign-key relationships."""
    return get_database_relationships()


@mcp.tool()
def find_join_path_tool(source_table: str, target_table: str) -> list:
    """Find the shortest relationship path between two tables."""
    return find_join_path(source_table, target_table)


@mcp.tool()
def get_join_conditions_tool(source_table: str, target_table: str) -> list:
    """Retrieve JOIN conditions between two tables."""
    return get_join_conditions(source_table, target_table)


@mcp.tool()
def export_query_csv(query: str) -> dict:
    """Export SELECT query results as CSV."""
    return export_to_csv(query)


@mcp.tool()
def export_query_json(query: str) -> dict:
    """Export SELECT query results as JSON."""
    return export_to_json(query)


if __name__ == "__main__":
    mcp.run(
        transport="streamable-http",
        host="127.0.0.1",
        port=8000
    )
