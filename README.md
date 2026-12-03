# QueryMind

**Agentic AI-Powered Database Intelligence MCP Server**

QueryMind is an MCP-based database intelligence service that allows AI agents and MCP-compatible applications to interact with SQL databases using natural language.

It combines LangGraph-based agentic workflows, SQL validation, human-in-the-loop approval, schema intelligence, and database operations through the Model Context Protocol (MCP).

## Features

### 1. Agentic Text-to-SQL

- Converts natural language questions into MySQL queries.
- Uses Groq LLM (`openai/gpt-oss-20b`) for SQL generation.
- Executes queries and generates natural language responses.
- Automatically corrects SQL errors with retry support.

### 2. SQL Validation and Safety

- SQL parsing and validation using SQLGlot.
- Identifies SQL operation types.
- Supports single-statement validation.
- SELECT queries can execute directly.
- Write operations require human approval through the LangGraph workflow.

### 3. Human-in-the-Loop

- Uses LangGraph interrupts for approval workflows.
- Supports approving or rejecting database operations.
- Resumes interrupted workflows using thread IDs.

### 4. Schema Intelligence

- Automatically discovers database foreign-key relationships.
- Builds a schema relationship graph using NetworkX.
- Finds join paths between database tables.
- Retrieves the join conditions required between tables.

### 5. Data Export

- Export SQL query results to CSV.
- Export SQL query results to JSON.
- Generates unique export files.

## MCP Tools

QueryMind currently exposes 13 MCP tools:

| Tool                       | Description                                |
| -------------------------- | ------------------------------------------ |
| `get_tables`               | Retrieves available database tables        |
| `get_schema`               | Retrieves database schema                  |
| `generate_sql`             | Generates SQL from natural language        |
| `validate_sql_query`       | Validates SQL queries                      |
| `execute_sql`              | Executes SQL queries                       |
| `get_sample_data`          | Retrieves sample table data                |
| `ask_database`             | Performs natural-language database queries |
| `approve_database`         | Approves or rejects pending operations     |
| `get_relationships`        | Retrieves foreign-key relationships        |
| `find_join_path_tool`      | Finds join paths between tables            |
| `get_join_conditions_tool` | Retrieves join conditions                  |
| `export_query_csv`         | Exports query results to CSV               |
| `export_query_json`        | Exports query results to JSON              |

## Architecture

```text
          MCP Client
              |
              v
       QueryMind MCP Server
          (FastMCP)
              |
              v
       LangGraph SQL Agent
              |
      +-------+--------+
      |       |        |
      v       v        v
   Generate Validate Approval
      SQL     SQL      Flow
              |
              v
       SQL Execution
              |
              v
        MySQL Database
              |
      +-------+--------+
      |                |
      v                v
 Schema Intelligence  Data Export
```

## Technology Stack

| Category               | Technologies          |
| ---------------------- | --------------------- |
| Language               | Python                |
| Agent Framework        | LangGraph             |
| LLM                    | Groq                  |
| MCP Framework          | FastMCP               |
| Database               | MySQL                 |
| Database Connectivity  | SQLAlchemy, PyMySQL   |
| SQL Validation         | SQLGlot               |
| Schema Graph           | NetworkX              |
| Workflow Persistence   | LangGraph MemorySaver |
| MCP Testing            | MCP Inspector         |
| Environment Management | Python dotenv         |

##
