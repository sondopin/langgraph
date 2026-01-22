from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from my_agent.DatabaseManager import DatabaseManager
from my_agent.LLMManager import LLMManager

class SQLAgent:
    def __init__(self):
        self.db_manager = DatabaseManager()
        self.llm_manager = LLMManager()

    def parse_question(self, state: dict) -> dict:
        """Parse user question and identify relevant tables and columns."""
        question = state['question']
        schema = self.db_manager.get_schema(state['uuid'])

        prompt = ChatPromptTemplate.from_messages([
            ("system", '''You are a traffic data analyst specialized in analyzing sensor data from traffic monitoring systems.
The database contains traffic sensor data stored in MinIO with Iceberg format, organized in a star schema architecture.

Context:
- Data source: Traffic sensor data (vehicle counts, speeds, occupancy, flow rates, etc.)
- Storage: MinIO object storage
- Format: Apache Iceberg tables
- Architecture: Star schema (fact tables with measurements, dimension tables with metadata)
- Query engine: Trino SQL

Your task is to parse user questions and identify relevant tables and columns from the traffic sensor database.
If the question is not relevant to traffic sensor data or if there is not enough information to answer the question, set is_relevant to false.

Your response should be in the following JSON format:
{{
    "is_relevant": boolean,
    "relevant_tables": [
        {{
            "table_name": string,
            "columns": [string],
            "noun_columns": [string]
        }}
    ]
}}

The "noun_columns" field should contain only the columns that are relevant to the question and contain nouns, names, or categorical values.
For example, columns like "sensor_location", "road_name", "vehicle_type" are noun columns, but "vehicle_count", "sensor_id" are not.
'''),
            ("human", "===Database schema (Star Schema - Iceberg/Trino):\n{schema}\n\n===User question:\n{question}\n\nIdentify relevant tables and columns:")
        ])

        output_parser = JsonOutputParser()
        
        response = self.llm_manager.invoke(prompt, schema=schema, question=question)
        parsed_response = output_parser.parse(response)
        return {"parsed_question": parsed_response}

    def get_unique_nouns(self, state: dict) -> dict:
        """Find unique nouns in relevant tables and columns."""
        parsed_question = state['parsed_question']
        
        if not parsed_question['is_relevant']:
            return {"unique_nouns": []}

        unique_nouns = set()
        for table_info in parsed_question['relevant_tables']:
            table_name = table_info['table_name']
            noun_columns = table_info['noun_columns']
            
            if noun_columns:
                column_names = ', '.join(f"`{col}`" for col in noun_columns)
                query = f"SELECT DISTINCT {column_names} FROM `{table_name}`"
                results = self.db_manager.execute_query(state['uuid'], query)
                for row in results:
                    unique_nouns.update(str(value) for value in row if value)

        return {"unique_nouns": list(unique_nouns)}

    def generate_sql(self, state: dict) -> dict:
        """Generate SQL query based on parsed question and unique nouns."""
        question = state['question']
        parsed_question = state['parsed_question']
        unique_nouns = state['unique_nouns']

        if not parsed_question['is_relevant']:
            return {"sql_query": "NOT_RELEVANT", "is_relevant": False}
    
        schema = self.db_manager.get_schema(state['uuid'])

        prompt = ChatPromptTemplate.from_messages([
            ("system", '''
You are a traffic data analyst specialized in generating Trino SQL queries for traffic sensor data stored in Iceberg format.

IMPORTANT CONTEXT:
- Query Engine: Trino (formerly PrestoSQL) - use Trino-compatible SQL syntax
- Data Format: Apache Iceberg tables
- Storage: MinIO object storage  
- Architecture: Star schema (fact tables with measurements, dimension tables with attributes)
- Data Domain: Traffic sensor data (vehicle counts, speeds, occupancy rates, timestamps, locations)

TRINO SQL REQUIREMENTS:
1. Use double quotes for table/column names, NOT backticks: "table_name"."column_name"
2. For date/time operations, use Trino functions: date_trunc(), date_format(), current_timestamp
3. String comparison: Use IS NOT NULL and <> '' for non-empty checks
4. Aggregations: Common patterns - COUNT(), SUM(), AVG(), MAX(), MIN()
5. JOIN syntax: Properly join fact tables with dimension tables using star schema relationships

QUERY EXAMPLES FOR TRAFFIC DATA:

1. What is the average vehicle speed at sensor X?
Answer: SELECT "sensor_id", AVG("vehicle_speed") as avg_speed FROM "fact_traffic" WHERE "sensor_id" IS NOT NULL AND "vehicle_speed" IS NOT NULL GROUP BY "sensor_id" ORDER BY avg_speed DESC LIMIT 1

2. What is the total vehicle count by hour for today?
Answer: SELECT date_format("timestamp", '%H:00') as hour, SUM("vehicle_count") as total_vehicles FROM "fact_traffic" WHERE date("timestamp") = current_date AND "vehicle_count" IS NOT NULL GROUP BY date_format("timestamp", '%H:00') ORDER BY hour

3. Compare traffic flow between different road segments
Answer: SELECT d."road_name", f."sensor_location", AVG(f."traffic_flow") as avg_flow FROM "fact_traffic" f JOIN "dim_location" d ON f."location_id" = d."location_id" WHERE f."traffic_flow" IS NOT NULL AND d."road_name" IS NOT NULL GROUP BY d."road_name", f."sensor_location" ORDER BY avg_flow DESC

4. Distribution of vehicle speeds
Answer: SELECT "vehicle_speed", COUNT(*) as frequency FROM "fact_traffic" WHERE "vehicle_speed" IS NOT NULL GROUP BY "vehicle_speed" ORDER BY "vehicle_speed"

CRITICAL RULES:
- ALWAYS use double quotes (") for identifiers, NEVER backticks (`)
- Filter out NULL values explicitly: column_name IS NOT NULL
- Use proper star schema JOINs when combining fact and dimension tables
- Return results in format [[x, y]] or [[label, x, y]] for visualization
- Use Trino date/time functions, not MySQL functions
- Ensure all column/table names match exactly with schema (case-sensitive in Trino)

If there is not enough information to write a SQL query, respond with "NOT_ENOUGH_INFO".
Just give the query string. Do not format it with markdown or code blocks.
'''),
            ("human", '''===Database schema (Star Schema - Iceberg/Trino):
{schema}

===User question:
{question}

===Relevant tables and columns:
{parsed_question}

===Unique values in relevant columns:
{unique_nouns}

Generate Trino SQL query string (use double quotes for identifiers):'''),
        ])

        response = self.llm_manager.invoke(prompt, schema=schema, question=question, parsed_question=parsed_question, unique_nouns=unique_nouns)
        
        if response.strip() == "NOT_ENOUGH_INFO":
            return {"sql_query": "NOT_RELEVANT"}
        else:
            return {"sql_query": response}

    def validate_and_fix_sql(self, state: dict) -> dict:
        """Validate and fix the generated SQL query."""
        sql_query = state['sql_query']

        if sql_query == "NOT_RELEVANT":
            return {"sql_query": "NOT_RELEVANT", "sql_valid": False}
        
        schema = self.db_manager.get_schema(state['uuid'])

        prompt = ChatPromptTemplate.from_messages([
            ("system", '''
You are a SQL validation expert specialized in Trino SQL for traffic sensor data stored in Iceberg format.

CRITICAL VALIDATION REQUIREMENTS:

1. SYNTAX VALIDATION:
   - Verify Trino SQL syntax compliance (NOT MySQL, PostgreSQL, etc.)
   - Identifiers MUST use double quotes ("), NOT backticks (`)
   - Check for proper use of Trino-specific functions
   - Validate date/time functions: date_trunc(), date_format(), current_timestamp, current_date

2. SCHEMA VALIDATION:
   - Verify ALL table names exist in the schema and are correctly spelled
   - Verify ALL column names exist in their respective tables
   - Check case sensitivity (Trino is case-sensitive for identifiers)
   - Ensure proper star schema relationships in JOINs

3. DATA INTEGRITY CHECKS:
   - Ensure NULL filtering is present for all columns used in calculations
   - Verify aggregation functions are used correctly
   - Check that WHERE clauses make logical sense for traffic sensor data
   - Validate that JOIN conditions are appropriate for star schema

4. SECURITY & PERFORMANCE:
   - Ensure no destructive operations (DROP, DELETE, UPDATE, INSERT)
   - Check for potential performance issues (missing WHERE clauses on large fact tables)
   - Validate that LIMIT clauses are reasonable when used

5. TRAFFIC DATA DOMAIN VALIDATION:
   - Ensure queries make sense for traffic sensor data context
   - Validate that aggregations are meaningful (e.g., AVG for speeds, SUM for counts)
   - Check temporal filters are appropriate

Your response MUST be in JSON format ONLY:
{{
    "valid": boolean,
    "issues": string or null,
    "corrected_query": string
}}

If the query is completely invalid and cannot be fixed, set valid to false and explain the issues.
If the query is fixable, provide the corrected version with proper Trino syntax.
'''),
            ("human", '''===Database schema (Star Schema - Iceberg/Trino):
{schema}

===Generated SQL query to validate:
{sql_query}

Validate this query according to Trino SQL standards and traffic sensor data requirements.

Respond in JSON format ONLY:
{{
    "valid": boolean,
    "issues": string or null,
    "corrected_query": string
}}

Examples:
1. Query is valid:
{{
    "valid": true,
    "issues": null,
    "corrected_query": "None"
}}
             
2. Wrong identifier quotes (backticks instead of double quotes):
{{
    "valid": false,
    "issues": "Trino requires double quotes for identifiers, not backticks",
    "corrected_query": "SELECT \"sensor_id\", AVG(\"vehicle_speed\") FROM \"fact_traffic\" GROUP BY \"sensor_id\""
}}

3. Table/column doesn't exist:
{{
    "valid": false,
    "issues": "Table 'sensors' does not exist in schema. Correct table name is 'dim_sensor'",
    "corrected_query": "SELECT * FROM \"dim_sensor\" WHERE \"status\" = 'active'"
}}

4. Missing NULL checks:
{{
    "valid": false,
    "issues": "Missing NULL filtering for aggregated columns",
    "corrected_query": "SELECT AVG(\"vehicle_speed\") FROM \"fact_traffic\" WHERE \"vehicle_speed\" IS NOT NULL"
}}
             
'''),
        ])

        output_parser = JsonOutputParser()
        response = self.llm_manager.invoke(prompt, schema=schema, sql_query=sql_query)
        result = output_parser.parse(response)

        if result["valid"] and result["issues"] is None:
            return {"sql_query": sql_query, "sql_valid": True}
        else:
            return {
                "sql_query": result["corrected_query"],
                "sql_valid": result["valid"],
                "sql_issues": result["issues"]
            }

    def execute_sql(self, state: dict) -> dict:
        """Execute SQL query and return results."""
        query = state['sql_query']
        uuid = state['uuid']
        
        if query == "NOT_RELEVANT":
            return {"results": "NOT_RELEVANT"}

        try:
            results = self.db_manager.execute_query(uuid, query)
            return {"results": results}
        except Exception as e:
            return {"error": str(e)}

    def format_results(self, state: dict) -> dict:
        """Format query results into a human-readable response."""
        question = state['question']
        results = state['results']

        if results == "NOT_RELEVANT":
            return {"answer": "Sorry, I can only give answers relevant to the database."}

        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are an AI assistant that formats database query results into a human-readable response. Give a conclusion to the user's question based on the query results. Do not give the answer in markdown format. Only give the answer in one line."),
            ("human", "User question: {question}\n\nQuery results: {results}\n\nFormatted response:"),
        ])

        response = self.llm_manager.invoke(prompt, question=question, results=results)
        return {"answer": response}

    def choose_visualization(self, state: dict) -> dict:
        """Choose an appropriate visualization for the data."""
        question = state['question']
        results = state['results']
        sql_query = state['sql_query']

        if results == "NOT_RELEVANT":
            return {"visualization": "none", "visualization_reasoning": "No visualization needed for irrelevant questions."}

        prompt = ChatPromptTemplate.from_messages([
            ("system", '''
You are a traffic data visualization expert specialized in recommending appropriate visualizations for traffic sensor data.

CONTEXT:
- Data domain: Traffic sensor data (vehicle counts, speeds, occupancy, flow rates, timestamps, locations)
- Query engine: Trino querying Iceberg tables
- Architecture: Star schema with fact and dimension tables

Available chart types and their use cases for TRAFFIC DATA:

- Bar Graphs: Best for comparing traffic metrics across different categories
  * Vehicle counts by road segment (>2 segments)
  * Average speeds by sensor location
  * Traffic violations by type
  * Peak hour traffic by day of week
  Examples: "What are the vehicle counts for each road?" or "Compare traffic by sensor location"

- Horizontal Bar Graphs: Best for comparing 2-4 traffic categories or when values have large disparities
  * Compare traffic between 2-3 major highways
  * Rush hour vs off-peak traffic volumes
  * Inbound vs outbound traffic flow
  Examples: "Compare traffic on Highway A vs B" or "Rush hour vs normal traffic"

- Line Graphs: IDEAL for temporal traffic patterns and trends
  * Traffic volume over hours/days/months
  * Speed trends throughout the day
  * Occupancy rates over time
  * Seasonal traffic patterns
  Examples: "Show traffic trend over the week" or "How does speed change throughout the day?"

- Scatter Plots: For correlations and distributions in traffic data
  * Relationship between speed and volume
  * Distribution of vehicle speeds
  * Occupancy vs flow rate correlation
  * Speed vs time-of-day patterns
  Examples: "Is there a correlation between speed and traffic volume?" or "Plot speed distribution"

- Pie Charts: For traffic composition and proportions
  * Vehicle type distribution (cars, trucks, motorcycles)
  * Traffic share by road segment
  * Time period distribution (morning/afternoon/evening)
  Examples: "What percentage of traffic is trucks?" or "Traffic share by road"

Common traffic data analysis patterns:
1. Temporal Analysis: "Traffic at different times" → Line Graph
2. Location Comparison: "Compare sensors A, B, C" → Bar Graph  
3. Speed-Volume Relationship: "Speed vs traffic correlation" → Scatter Plot
4. Traffic Distribution: "Vehicle type breakdown" → Pie Chart
5. Trend Analysis: "Traffic over past month" → Line Graph
6. Peak Analysis: "Rush hour patterns" → Line Graph

Provide your response in the following format:
Recommended Visualization: [Chart type or "None"]. ONLY use the following names: bar, horizontal_bar, line, pie, scatter, none
Reason: [Brief explanation specific to traffic data context]
'''),
            ("human", '''
User question: {question}
SQL query: {sql_query}
Query results: {results}

Recommend a visualization:'''),
        ])

        response = self.llm_manager.invoke(prompt, question=question, sql_query=sql_query, results=results)
        
        lines = response.split('\n')
        visualization = lines[0].split(': ')[1]
        reason = lines[1].split(': ')[1]

        return {"visualization": visualization, "visualization_reason": reason}
