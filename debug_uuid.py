
import typing
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun

wiki = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=3, lang="en")
)

print("Checking wiki.run type hints...")
try:
    hints = typing.get_type_hints(wiki.run)
    print("Hints:", hints)
except Exception as e:
    print("Error getting hints for wiki.run:", e)

print("\nChecking wrapper function type hints...")
def wiki_wrapper(query: str) -> str:
    return wiki.run(query)

try:
    hints = typing.get_type_hints(wiki_wrapper)
    print("Wrapper Hints:", hints)
except Exception as e:
    print("Error getting hints for wrapper:", e)
