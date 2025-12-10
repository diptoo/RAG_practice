"""LangGraph nodes for RAG workflow"""

from src.state.rag_state import RAGState

class RAGNodes:
    """Contains node functions for RAG workflow"""
    
    def __init__(self, retriever, llm):
        """
        Initialize RAG nodes
        
        Args:
            retriever: Document retriever instance
            llm: Language model instance
        """
        self.retriever = retriever
        self.llm = llm
    
    def retrieve_docs(self, state: RAGState) -> RAGState:
        """
        Retrieve relevant documents node
        
        Args:
            state: Current RAG state
            
        Returns:
            Updated RAG state with retrieved documents
        """
        docs = self.retriever.invoke(state.question)
        return RAGState(
            question=state.question,
            retrieved_docs=docs
        )
    
    def generate_answer(self, state: RAGState) -> RAGState:
        """
        Generate answer from retrieved documents node
        
        Args:
            state: Current RAG state with retrieved documents
            
        Returns:
            Updated RAG state with generated answer
        """
        # Combine retrieved documents into context
        context = "\n\n".join([doc.page_content for doc in state.retrieved_docs])
        
        # Debug logging
        print(f"\n--- Retrieved {len(state.retrieved_docs)} documents ---")
        for i, doc in enumerate(state.retrieved_docs):
            print(f"Doc {i+1} Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"Content Preview: {doc.page_content[:100]}...")
        
        # Create prompt with source metadata included
        context_with_sources = "\n\n".join([
            f"[Source: {doc.metadata.get('source', 'Unknown')}]\n{doc.page_content}" 
            for doc in state.retrieved_docs
        ])
        
        # Create prompt
        prompt = f"""You are a helpful assistant for a banking RAG application. 
Answer the question based ONLY on the provided context. 
If the answer is not in the context, say "I don't know" or "The information is not available in the documents".
Do not hallucinate or make up information.
Maintain the language of the query (Bangla or English).

IMPORTANT - SOURCE ATTRIBUTION:
- You are receiving context from MULTIPLE different documents (see [Source: ...] markers).
- If you find the SAME TOPIC in DIFFERENT documents with DIFFERENT values, you MUST:
  1. Report BOTH findings separately
  2. Specify which document provided which information
  3. Use the format: "According to [Document Name]: [the information]"
- Example: "According to Document A: The rate is 9%. According to Document B: The rate is 8.5%."
- NEVER merge conflicting information without clear attribution.

Context:
{context_with_sources}

Question: {state.question}"""
        
        # Generate response
        response = self.llm.invoke(prompt)
        
        return RAGState(
            question=state.question,
            retrieved_docs=state.retrieved_docs,
            answer=response.content
        )