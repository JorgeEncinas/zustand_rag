# =====================================================================
# 0. Key Functions For LLM invoke protection
# =====================================================================

from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

def is_rate_limit_error(exception: BaseException) -> bool:
    """ Detects 429 RESOURCE_EXHAUSTED from Google Gemini API."""
    err_str = str(exception).lower()
    return "429" in err_str or "resource_exhausted" in err_str or "quota" in err_str

@retry(
    retry=retry_if_exception_type(Exception),
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=3, max=15),
    reraise=True
)
def safe_llm_invoke(llm_runnable, prompt):
    """Executes an LLM call with exponential backoff on 429 rate limit bursts."""
    try:
        return llm_runnable.invoke(prompt)
    except Exception as e:
        if is_rate_limit_error(e):
            print(f"[RATE LIMIT] 429 encountered. Backing off before retrying...")
        raise e
    