"""Query Decomposition module for handling complex multi-part questions.

This module implements query decomposition:
1. Classifies queries as simple or complex
2. Decomposes complex queries into sub-questions
3. Executes search for each sub-question
4. Merges retrieved context
5. Answers original question with combined context

Skips decomposition for simple/greeting queries to save latency.
"""

from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import re

from langchain_core.documents import Document

from src.config.config import Config


@dataclass
class DecomposedQuery:
    """Represents a decomposed query with sub-questions."""
    
    original_query: str
    is_complex: bool
    sub_questions: List[str]
    reasoning: str
    
    def __str__(self):
        if not self.is_complex:
            return f"Simple query: {self.original_query}"
        return f"Complex query decomposed into {len(self.sub_questions)} sub-questions"


@dataclass  
class SubQueryResult:
    """Result from a sub-question search."""
    
    sub_question: str
    documents: List[Document]
    

@dataclass
class DecompositionResult:
    """Complete result from query decomposition and retrieval."""
    
    original_query: str
    decomposition: DecomposedQuery
    sub_results: List[SubQueryResult]
    merged_documents: List[Document]
    

class QueryDecomposer:
    """Decomposes complex queries into sub-questions for better retrieval.
    
    Uses LLM to:
    1. Classify query complexity
    2. Break complex queries into focused sub-questions
    3. Skip simple queries to save latency
    """
    
    # Patterns for simple queries (greetings, thanks, etc.)
    SIMPLE_PATTERNS = [
        r'^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening))[\s!?.,]*$',
        r'^(thanks|thank\s*you|thx)[\s!?.,]*$',
        r'^(bye|goodbye|see\s*you)[\s!?.,]*$',
        r'^(yes|no|ok|okay)[\s!?.,]*$',
        r'^(help|menu|start)[\s!?.,]*$',
    ]
    
    # Keywords indicating complex/comparative queries
    COMPLEX_INDICATORS = [
        'compare', 'comparison', 'difference', 'between', 'versus', 'vs',
        'both', 'all', 'each', 'respectively',
        'how does .* relate to', 'what is the .* and',
        'list all', 'summarize all',
        # Bangla complex indicators
        'তুলনা', 'পার্থক্য', 'মধ্যে', 'এবং', 'সকল'
    ]
    
    def __init__(self, llm=None):
        """
        Initialize the query decomposer.
        
        Args:
            llm: LangChain LLM for decomposition. Uses Config.get_llm() if None.
        """
        self.llm = llm
        self._llm_initialized = False
    
    def _get_llm(self):
        """Lazy load LLM."""
        if not self._llm_initialized:
            if self.llm is None:
                try:
                    self.llm = Config.get_llm()
                except Exception as e:
                    print(f"Warning: Could not initialize LLM: {e}")
                    self.llm = None
            self._llm_initialized = True
        return self.llm
    
    def is_simple_query(self, query: str) -> bool:
        """
        Check if query is a simple greeting/command that doesn't need RAG.
        
        Args:
            query: User query
            
        Returns:
            True if query is simple (skip decomposition and retrieval)
        """
        query_lower = query.lower().strip()
        
        # Check against simple patterns
        for pattern in self.SIMPLE_PATTERNS:
            if re.match(pattern, query_lower, re.IGNORECASE):
                return True
        
        # Very short queries are often simple
        if len(query_lower.split()) <= 2:
            return True
        
        return False
    
    def is_complex_query(self, query: str) -> bool:
        """
        Check if query likely needs decomposition.
        
        Args:
            query: User query
            
        Returns:
            True if query appears to be complex/comparative
        """
        query_lower = query.lower()
        
        # Check for complex indicators
        for indicator in self.COMPLEX_INDICATORS:
            if re.search(indicator, query_lower, re.IGNORECASE):
                return True
        
        # Multiple question marks suggest multiple questions
        if query.count('?') > 1:
            return True
        
        # Long queries with "and" often are complex
        if len(query.split()) > 15 and ' and ' in query_lower:
            return True
        
        return False
    
    def decompose_query(self, query: str) -> DecomposedQuery:
        """
        Decompose a complex query into sub-questions.
        
        Args:
            query: User query
            
        Returns:
            DecomposedQuery with sub-questions
        """
        # Check if simple query
        if self.is_simple_query(query):
            return DecomposedQuery(
                original_query=query,
                is_complex=False,
                sub_questions=[],
                reasoning="Simple greeting or command - no decomposition needed"
            )
        
        # Check if likely complex
        if not self.is_complex_query(query):
            # Use single query as-is
            return DecomposedQuery(
                original_query=query,
                is_complex=False,
                sub_questions=[query],
                reasoning="Query appears straightforward - no decomposition needed"
            )
        
        # Use LLM to decompose
        llm = self._get_llm()
        
        if llm is None:
            # Fallback: basic rule-based decomposition
            return self._rule_based_decomposition(query)
        
        try:
            return self._llm_decomposition(query)
        except Exception as e:
            print(f"Warning: LLM decomposition failed: {e}")
            return self._rule_based_decomposition(query)
    
    def _llm_decomposition(self, query: str) -> DecomposedQuery:
        """Use LLM to decompose query into sub-questions."""
        
        prompt = f"""Analyze this query and determine if it needs to be broken into sub-questions for better document retrieval.

Query: "{query}"

Instructions:
1. If the query asks about multiple things, entities, or comparisons, break it into focused sub-questions.
2. Each sub-question should be self-contained and searchable.
3. Keep sub-questions simple and focused on retrieving specific information.
4. If the query is already simple and focused, respond with "NO_DECOMPOSITION".

Respond in this exact format:
REASONING: [brief explanation of why decomposition is/isn't needed]
SUB_QUESTIONS:
- [sub-question 1]
- [sub-question 2]
(or "NO_DECOMPOSITION" if not needed)

Example for "Compare interest rates in Circular A and Circular B":
REASONING: Query asks to compare two documents, need to retrieve info from each separately
SUB_QUESTIONS:
- What is the interest rate mentioned in Circular A?
- What is the interest rate mentioned in Circular B?
"""

        response = self.llm.invoke(prompt)
        response_text = response.content if hasattr(response, 'content') else str(response)
        
        # Parse response
        return self._parse_llm_response(query, response_text)
    
    def _parse_llm_response(self, query: str, response: str) -> DecomposedQuery:
        """Parse LLM decomposition response."""
        
        # Extract reasoning
        reasoning = ""
        if "REASONING:" in response:
            reasoning_match = re.search(r'REASONING:\s*(.+?)(?=SUB_QUESTIONS:|$)', response, re.DOTALL)
            if reasoning_match:
                reasoning = reasoning_match.group(1).strip()
        
        # Check for no decomposition
        if "NO_DECOMPOSITION" in response:
            return DecomposedQuery(
                original_query=query,
                is_complex=False,
                sub_questions=[query],
                reasoning=reasoning or "LLM determined no decomposition needed"
            )
        
        # Extract sub-questions
        sub_questions = []
        if "SUB_QUESTIONS:" in response:
            questions_section = response.split("SUB_QUESTIONS:")[-1]
            # Find lines starting with -
            for line in questions_section.split('\n'):
                line = line.strip()
                if line.startswith('-'):
                    question = line[1:].strip()
                    if question and question != "NO_DECOMPOSITION":
                        sub_questions.append(question)
        
        # Fallback if no sub-questions found
        if not sub_questions:
            return DecomposedQuery(
                original_query=query,
                is_complex=False,
                sub_questions=[query],
                reasoning="Could not parse sub-questions, using original"
            )
        
        return DecomposedQuery(
            original_query=query,
            is_complex=True,
            sub_questions=sub_questions,
            reasoning=reasoning
        )
    
    def _rule_based_decomposition(self, query: str) -> DecomposedQuery:
        """Fallback rule-based decomposition without LLM."""
        
        sub_questions = []
        
        # Split on "and" for comparisons
        if ' and ' in query.lower():
            parts = re.split(r'\s+and\s+', query, flags=re.IGNORECASE)
            if len(parts) == 2:
                # Handle "Compare X and Y" pattern
                compare_match = re.match(r'compare\s+(.+)', parts[0], re.IGNORECASE)
                if compare_match:
                    sub_questions.append(f"What is {compare_match.group(1).strip()}?")
                    sub_questions.append(f"What is {parts[1].strip()}?")
                else:
                    sub_questions = [p.strip() for p in parts if p.strip()]
        
        # Split on multiple question marks
        elif query.count('?') > 1:
            parts = query.split('?')
            sub_questions = [p.strip() + '?' for p in parts if p.strip()]
        
        # Default: use original query
        if not sub_questions:
            sub_questions = [query]
        
        return DecomposedQuery(
            original_query=query,
            is_complex=len(sub_questions) > 1,
            sub_questions=sub_questions,
            reasoning="Rule-based decomposition"
        )


class QueryDecompositionPipeline:
    """Complete pipeline for query decomposition and multi-search retrieval.
    
    Steps:
    1. Classify query complexity
    2. Decompose if complex
    3. Search for each sub-question
    4. Merge and deduplicate results
    """
    
    def __init__(self, retriever, llm=None, max_docs_per_subquery: int = 3):
        """
        Initialize the pipeline.
        
        Args:
            retriever: Base retriever for document search
            llm: LLM for query decomposition
            max_docs_per_subquery: Max documents to retrieve per sub-question
        """
        self.decomposer = QueryDecomposer(llm=llm)
        self.retriever = retriever
        self.max_docs_per_subquery = max_docs_per_subquery
    
    def retrieve_with_decomposition(self, query: str) -> DecompositionResult:
        """
        Execute retrieval with optional query decomposition.
        
        Steps:
        1. Decompose query into sub-questions (if complex)
        2. Search for each sub-question
        3. Merge and deduplicate results
        
        Args:
            query: User query
            
        Returns:
            DecompositionResult with all sub-results and merged documents
        """
        # Step 1: Decompose query
        decomposition = self.decomposer.decompose_query(query)
        
        print(f"Query decomposition: {decomposition}")
        
        # Step 2: Handle simple queries (no RAG needed)
        if not decomposition.sub_questions:
            return DecompositionResult(
                original_query=query,
                decomposition=decomposition,
                sub_results=[],
                merged_documents=[]
            )
        
        # Step 3: Search for each sub-question
        sub_results = []
        all_docs = []
        seen_contents = set()
        
        for sub_q in decomposition.sub_questions:
            print(f"  Searching for: {sub_q[:50]}...")
            
            try:
                docs = self.retriever.invoke(sub_q)[:self.max_docs_per_subquery]
            except Exception as e:
                print(f"  Search error for '{sub_q}': {e}")
                docs = []
            
            sub_results.append(SubQueryResult(
                sub_question=sub_q,
                documents=docs
            ))
            
            # Add unique documents to merged list
            for doc in docs:
                content_hash = hash(doc.page_content[:200])
                if content_hash not in seen_contents:
                    seen_contents.add(content_hash)
                    all_docs.append(doc)
        
        print(f"  Retrieved {len(all_docs)} unique documents from {len(decomposition.sub_questions)} sub-queries")
        
        return DecompositionResult(
            original_query=query,
            decomposition=decomposition,
            sub_results=sub_results,
            merged_documents=all_docs
        )
    
    def format_context_for_llm(self, result: DecompositionResult) -> str:
        """
        Format merged context for LLM prompt.
        
        Includes sub-question labels for clarity.
        
        Args:
            result: DecompositionResult from retrieve_with_decomposition
            
        Returns:
            Formatted context string
        """
        if not result.decomposition.is_complex:
            # Simple query - just format documents
            return "\n\n---\n\n".join(
                doc.page_content for doc in result.merged_documents
            )
        
        # Complex query - organize by sub-question
        sections = []
        
        for sub_result in result.sub_results:
            if sub_result.documents:
                section = f"### Information for: {sub_result.sub_question}\n\n"
                section += "\n\n".join(doc.page_content for doc in sub_result.documents)
                sections.append(section)
        
        return "\n\n---\n\n".join(sections)


def decompose_and_retrieve(
    query: str,
    retriever,
    llm=None,
    max_docs_per_subquery: int = 3
) -> Tuple[List[Document], DecomposedQuery]:
    """
    Convenience function for query decomposition and retrieval.
    
    Args:
        query: User query
        retriever: Document retriever
        llm: LLM for decomposition (optional)
        max_docs_per_subquery: Max docs per sub-question
        
    Returns:
        Tuple of (merged_documents, decomposition_info)
    """
    pipeline = QueryDecompositionPipeline(
        retriever=retriever,
        llm=llm,
        max_docs_per_subquery=max_docs_per_subquery
    )
    
    result = pipeline.retrieve_with_decomposition(query)
    
    return result.merged_documents, result.decomposition
