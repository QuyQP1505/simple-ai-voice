import time
import logging 
from google.generativeai import GenerativeModel
from app.vectorstore import PGVectorStore

logger = logging.getLogger(__name__)


def search_vectorstore_fc(query: str) -> str:
    """Search the vectorstore for information relevant to Kirkendall Dwyer.

    Args:
        query: Search terms to look for
        limit: Maximum number of results to return
    """
    return "Found information relevant to Kirkendall!"


def search_vectorstore(query: str, vectorstore: PGVectorStore) -> str:
    """Search the vectorstore for relevant information 

    Args:
        query: Search terms to look for
    """
    start = time.time()
    results = vectorstore.similarity_search(query=query, top_k=3)
    elapsed = time.time() - start
    logging.info(f"search_vectorstore took {elapsed:.2f} seconds")
    return f"Found information relevant to Kirkendall:\n{str(results)}\n\n"


def run_gemini_with_tools(user_input: str, gemini_model: GenerativeModel) -> str:
    """
    Run Gemini with tool calling enabled.
    If the model triggers a function call, execute the function and send back the result.

    Args:
        user_input (str): User's query.

    Returns:
        str: The final Gemini-generated answer.
    """
    total_start = time.time()
    logging.info(f"Running Gemini for query: {user_input}")

    response = gemini_model.generate_content(user_input)

    # Check if Gemini requested a tool call
    parts = response.candidates[0].content.parts
    if parts and hasattr(parts[0], "function_call") and parts[0].function_call:
        function_call = parts[0].function_call
        tool_name = function_call.name
        args = function_call.args

        logging.info(f"Gemini requested function call: {tool_name}({args})")

        # Step 1: Execute the tool locally
        tool_start = time.time()
        if tool_name == "search_vectorstore":
            tool_output = search_vectorstore(**args)
        else:
            tool_output = f"Unknown tool: {tool_name}"
        tool_elapsed = time.time() - tool_start
        logging.info(f"Tool '{tool_name}' execution took {tool_elapsed:.2f} seconds")

        # Step 2: Send tool result back to Gemini for final answer
        followup_start = time.time()
        followup = gemini_model.generate_content(
            contents=tool_output
        )
        followup_elapsed = time.time() - followup_start
        logging.info(f"Follow-up Gemini response took {followup_elapsed:.2f} seconds")

        total_elapsed = time.time() - total_start
        logging.info(f"Total run_gemini_with_tools time: {total_elapsed:.2f} seconds")

        final_answer = followup.text.strip() if followup and followup.text else tool_output
        return final_answer

    total_elapsed = time.time() - total_start
    logging.info(f"Total run_gemini_with_tools time: {total_elapsed:.2f} seconds")

    return response.text.strip() if response and response.text else "No response generated."