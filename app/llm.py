import logging
import asyncio
from functools import partial
from app.tools import search_vectorstore

logger = logging.getLogger(__name__)


async def gemini_response(chat_session, user_prompt):
    """Get a response from the Gemini API and stream it."""
    try:
        response = await chat_session.send_message_async(user_prompt)
        return response.text
    except Exception as e:
        logger.error(f"Error getting Gemini response: {str(e)}")
        raise


async def gemini_response_with_tools(chat_session, user_prompt: str, vectorstore) -> str:
    """
    Async Gemini response that supports tool calling (like search_vectorstore).
    """
    try:
        response = await chat_session.send_message_async(user_prompt)

        # Extract model response parts
        parts = response.candidates[0].content.parts

        # Check if Gemini called a function/tool
        if parts and hasattr(parts[0], "function_call") and parts[0].function_call:
            function_call = parts[0].function_call
            tool_name = function_call.name
            args = function_call.args

            logger.info(f"Gemini requested tool: {tool_name}({args})")

            # Step 1: Execute tool locally
            if tool_name == "search_vectorstore_fc":
                # If search_vectorstore is sync, wrap in thread
                loop = asyncio.get_event_loop()
                func = partial(search_vectorstore, vectorstore=vectorstore, **args)
                tool_output = await loop.run_in_executor(None, func)
            else:
                tool_output = f"Unknown tool: {tool_name}"

            # Step 2: Send tool output back to Gemini for follow-up answer
            followup = await chat_session.send_message_async(tool_output)

            final_text = followup.text.strip() if followup and followup.text else tool_output
            logger.info(f"Final Gemini answer after tool call: {final_text}")
            return final_text

        # No tool call — just a normal response
        return response.text.strip() if response and response.text else "No response."

    except Exception as e:
        logger.error(f"Error in gemini_response_with_tools: {str(e)}", exc_info=True)
        return "Sorry, something went wrong while generating a response."
