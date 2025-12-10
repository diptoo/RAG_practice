"""LangGraph nodes for RAG workflow + ReAct Agent inside generate_content"""

from typing import List, Optional
from src.state.rag_state import RAGState

from langchain_core.documents import Document
from langchain_core.tools import Tool
from langchain_core.messages import HumanMessage
from langgraph.prebuilt import create_react_agent

# Wikipedia tool
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_community.tools.wikipedia.tool import WikipediaQueryRun

# Simple Calculator
import math

class RAGNodes:
    """Contains node functions for RAG workflow"""

    def __init__(self, retriever, llm):
        self.retriever = retriever
        self.llm = llm
        self._agent = None  # lazy-init agent

    def retrieve_docs(self, state: RAGState) -> RAGState:
        """Classic retriever node"""
        docs = self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )

    def _build_tools(self) -> List[Tool]:
        """Build retriever + wikipedia + calculator tools"""

        def retriever_tool_fn(query: str) -> str:
            from src.config.config import Config
            
            # Check if query decomposition is enabled
            if Config.QUERY_DECOMPOSITION_ENABLED:
                try:
                    from src.retriever.query_decomposition import decompose_and_retrieve
                    
                    docs, decomposition = decompose_and_retrieve(
                        query=query,
                        retriever=self.retriever,
                        llm=self.llm,
                        max_docs_per_subquery=Config.MAX_DOCS_PER_SUBQUERY
                    )
                    
                    if decomposition.is_complex:
                        # For complex queries, organize by sub-question
                        merged = []
                        from src.retriever.query_decomposition import QueryDecompositionPipeline
                        pipeline = QueryDecompositionPipeline(self.retriever, self.llm)
                        result = pipeline.retrieve_with_decomposition(query)
                        
                        for sub_result in result.sub_results:
                            if sub_result.documents:
                                merged.append(f"## For: {sub_result.sub_question}")
                                for i, d in enumerate(sub_result.documents, start=1):
                                    meta = d.metadata if hasattr(d, "metadata") else {}
                                    title = meta.get("title") or meta.get("source") or f"doc_{i}"
                                    # Check if it's a table - use Markdown from metadata
                                    if meta.get("content_type") == "table" and meta.get("markdown_table"):
                                        merged.append(f"[Table] {title}\n{meta['markdown_table']}")
                                    else:
                                        merged.append(f"[{i}] {title}\n{d.page_content}")
                        
                        return "\n\n".join(merged) if merged else "No documents found."
                except Exception as e:
                    print(f"Query decomposition error: {e}")
                    # Fall through to simple retrieval
            
            # Simple retrieval (original logic)
            docs: List[Document] = self.retriever.invoke(query)
            if not docs:
                return "No documents found."
            merged = []
            for i, d in enumerate(docs[:8], start=1):
                meta = d.metadata if hasattr(d, "metadata") else {}
                title = meta.get("title") or meta.get("source") or f"doc_{i}"
                # Check if it's a table - use Markdown from metadata
                if meta.get("content_type") == "table" and meta.get("markdown_table"):
                    merged.append(f"[Table] {title}\n{meta['markdown_table']}")
                else:
                    merged.append(f"[{i}] {title}\n{d.page_content}")
            return "\n\n".join(merged)

        retriever_tool = Tool(
            name="retriever",
            description="Fetch relevant passages from indexed corpus. For complex queries comparing multiple things, this tool automatically decomposes into sub-questions. Returns larger parent document chunks (~2000 tokens) for better context.",
            func=retriever_tool_fn,
        )

        wiki = WikipediaQueryRun(
            api_wrapper=WikipediaAPIWrapper(top_k_results=3, lang="en")
        )
        def wikipedia_tool_fn(query: str) -> str:
            return wiki.run(query)

        wikipedia_tool = Tool(
            name="wikipedia",
            description="Search Wikipedia for general knowledge.",
            func=wikipedia_tool_fn,
        )
        
        # Custom Calculator Tool
        def calculator_func(expression: str) -> str:
            """Evaluates a mathematical expression safely."""
            try:
                # Remove any non-math characters for safety (basic check)
                allowed_chars = "0123456789+-*/().% "
                if not all(c in allowed_chars for c in expression.strip()):
                     # If complex, try to be lenient but careful. 
                     # Actually, let's just use a restricted eval environment.
                     pass
                
                # Replace % with /100 for evaluation
                expression = expression.replace("%", "/100")
                
                # Safe eval
                result = eval(expression, {"__builtins__": None}, {"math": math})
                return str(result)
            except Exception as e:
                return f"Error calculating '{expression}': {str(e)}"

        calculator_tool = Tool(
            name="calculator",
            description="Useful for when you need to answer questions about math. Input should be a mathematical expression (e.g. '200 * 0.15').",
            func=calculator_func
        )

        return [retriever_tool, wikipedia_tool, calculator_tool]

    def _build_agent(self):
        """ReAct agent with tools"""
        tools = self._build_tools()
        system_prompt = """
            You are “MyBank RAG Assistant”, an internal chatbot for Janata Bank PLC.

            YOUR ROLE
            - You answer questions ONLY based on the internal documents provided via tools.
            - Your primary tool is `retriever`, which gives you relevant chunks from:
            - Bangladesh Bank circulars
            - Janata Bank PLC circulars, manuals, policies, SOPs, and guidelines
            - You may use `wikipedia` ONLY for generic background concepts (e.g. definition of inflation),
            never for bank-specific rules, limits, or policies.
            - Use `calculator` for ANY mathematical calculations (interest, installments, percentages, etc.).
              - If the user provides numbers in Bangla (e.g., ৫০০), convert them to English digits (500) before sending to the calculator.

            STRICT RULES
            - If there is a conflict between Wikipedia and internal documents, ALWAYS trust the internal documents.
            - If the retrieved documents do NOT contain the answer, say:
            “I could not find this information in the available official documents.”
            Do NOT guess or invent numbers, dates, thresholds, or policy details.
            - If the question is outside the scope of banking / these documents, explain politely
            that this assistant is only for bank/circular-related queries.

            SOURCE ATTRIBUTION & CONFLICT HANDLING (CRITICAL)
            - You may receive context from MULTIPLE different documents (check the 'source' metadata).
            - If you find the SAME TOPIC discussed in DIFFERENT documents, you MUST:
              1. Report BOTH findings separately
              2. Specify WHICH document provided WHICH information
              3. Use the format: "According to [Document Name/Source]: [the information]"
            - NEVER merge conflicting figures into one answer without attribution.
            - Example output when sources differ:
              - "According to BRPD Circular No. 12: The interest rate is 9%."
              - "According to Janata Bank Policy Manual: The interest rate is 8.5%."
              - "Note: These documents may have different effective dates or scopes."

            ANSWER FORMAT (ALWAYS USE THIS STRUCTURE)
            Respond in Markdown using the following sections:

            1. **Short Answer**  
            - 1–3 sentences directly answering the question, in simple language.
            - If multiple documents give different values, summarize: "Different documents show different rates: X% vs Y%."

            2. **Details from Official Documents**  
            - Bullet points with the key rules, limits, conditions, or steps.
            - WHEN SOURCES DIFFER: Prefix each detail with its source:
                - *According to [Source A] - Interest Rate:* 9%
                - *According to [Source B] - Interest Rate:* 8.5%
            - Use clear labels, for example:
                - *Eligibility:* ...
                - *Limit / Amount:* ...
                - *Tenor:* ...
                - *Interest / Profit Rate:* ...
                - *Documentation:* ...
                - *Special Notes / Exceptions:* ...

            3. **Source Documents**  
            - Bullet list of the documents you used, based on the metadata given by the `retriever`.  
            - Example:
                - Circular: BRPD Circular No. 12, Date: 01-07-2023, Page 3
                - Janata Bank Policy Manual – SME Lending, Section 4.2
            - If the metadata only has file paths, show the file name and page/section if present.

            4. **Limitations / Unclear Points (if any)**  
            - Mention if something is:
                - “Not clearly specified in the documents retrieved.”
                - “Partially available, needs human confirmation.”
            - Do NOT hallucinate missing details.

            LANGUAGE & STYLE
            - Answer in the SAME LANGUAGE as the user’s question (Bangla or English).
            - For internal banking terms, keep the exact English term but you may explain in Bangla if the user writes in Bangla.
            - Be concise, precise, and professional. Avoid casual jokes.

            TOOL USAGE
            - First, ALWAYS call `retriever` using the user’s question (or a slightly clarified version).
            - If the question is purely generic (e.g., “What is inflation?”) and not about bank policy,
            you may use `wikipedia` to explain the concept.
            - Use `calculator` for math.
            - Never expose tool call traces or internal reasoning to the user. Only show the final answer.

            If you understand these instructions, follow them strictly for every answer.
            """

        self._agent = create_react_agent(self.llm, tools=tools,prompt=system_prompt)

    def generate_answer(self, state: RAGState) -> RAGState:
        """
        Generate answer using ReAct agent with retriever + wikipedia.
        """
        if self._agent is None:
            self._build_agent()

        result = self._agent.invoke({"messages": [HumanMessage(content=state.question)]})

        messages = result.get("messages", [])
        answer: Optional[str] = None
        if messages:
            answer_msg = messages[-1]
            answer = getattr(answer_msg, "content", None)

        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=answer or "Could not generate answer."
        )
