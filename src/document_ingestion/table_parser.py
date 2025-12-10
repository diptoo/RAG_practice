"""Table Parser module for extracting and processing tables from PDFs.

This module provides specialized parsing for financial PDF tables:
1. Detects tables in PDFs using pdfplumber
2. Converts tables to Markdown format (preserving structure)
3. Generates LLM summaries for embedding
4. Keeps tables intact (no chunking)
5. Embeds summaries but returns full Markdown tables

Supports multi-page tables by tracking table continuation patterns.
"""

import os
from typing import List, Dict, Optional, Tuple, Any
from dataclasses import dataclass
import hashlib

import pdfplumber
from langchain_core.documents import Document

from src.config.config import Config


@dataclass
class ExtractedTable:
    """Represents an extracted table from a PDF."""
    
    # Original table data (list of rows, each row is list of cells)
    data: List[List[str]]
    # Markdown representation of the table
    markdown: str
    # LLM-generated summary for embedding
    summary: str
    # Source metadata
    source: str
    page_numbers: List[int]
    table_index: int
    # Unique identifier
    table_id: str
    
    def to_document(self, use_summary_for_content: bool = True) -> Document:
        """
        Convert to LangChain Document.
        
        Args:
            use_summary_for_content: If True, page_content is summary (for embedding).
                                     The full markdown is stored in metadata.
        """
        if use_summary_for_content:
            content = self.summary
        else:
            content = self.markdown
        
        return Document(
            page_content=content,
            metadata={
                "source": self.source,
                "page_numbers": self.page_numbers,
                "table_index": self.table_index,
                "table_id": self.table_id,
                "content_type": "table",
                "markdown_table": self.markdown,  # Full table for LLM context
                "original_table_content": self.markdown,  # Alias for compatibility
                "is_summary": use_summary_for_content
            }
        )


class TableParser:
    """Parses tables from PDF documents.
    
    Uses pdfplumber for table detection and extraction.
    Generates LLM summaries for semantic search.
    """
    
    def __init__(self, llm=None):
        """
        Initialize the table parser.
        
        Args:
            llm: LangChain LLM for generating table summaries.
                 If None, will use Config.get_llm().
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
                    print(f"Warning: Could not initialize LLM for table summaries: {e}")
                    self.llm = None
            self._llm_initialized = True
        return self.llm
    
    def _clean_cell(self, cell: Any) -> str:
        """Clean and normalize a table cell value."""
        if cell is None:
            return ""
        text = str(cell).strip()
        # Replace newlines within cells with spaces
        text = " ".join(text.split())
        return text
    
    def _table_to_markdown(self, table_data: List[List[str]], has_header: bool = True) -> str:
        """
        Convert table data to Markdown format.
        
        Args:
            table_data: 2D list of cell values
            has_header: If True, first row is treated as header
            
        Returns:
            Markdown-formatted table string
        """
        if not table_data or not table_data[0]:
            return ""
        
        # Clean all cells
        cleaned = [[self._clean_cell(cell) for cell in row] for row in table_data]
        
        # Get max column widths for alignment
        num_cols = max(len(row) for row in cleaned)
        col_widths = [0] * num_cols
        
        for row in cleaned:
            for i, cell in enumerate(row):
                if i < num_cols:
                    col_widths[i] = max(col_widths[i], len(cell))
        
        # Ensure minimum width
        col_widths = [max(w, 3) for w in col_widths]
        
        lines = []
        
        for row_idx, row in enumerate(cleaned):
            # Pad row to have correct number of columns
            padded_row = row + [""] * (num_cols - len(row))
            
            # Format cells with padding
            cells = [cell.ljust(col_widths[i]) for i, cell in enumerate(padded_row)]
            line = "| " + " | ".join(cells) + " |"
            lines.append(line)
            
            # Add separator after header
            if row_idx == 0 and has_header:
                separator = "|" + "|".join(["-" * (w + 2) for w in col_widths]) + "|"
                lines.append(separator)
        
        return "\n".join(lines)
    
    def _generate_table_id(self, source: str, page_numbers: List[int], table_index: int) -> str:
        """Generate a unique ID for a table."""
        key = f"{source}:{page_numbers}:{table_index}"
        return hashlib.md5(key.encode()).hexdigest()[:12]
    
    def _generate_summary(self, markdown_table: str, source: str, table_data: List[List[str]] = None) -> str:
        """
        Generate an LLM summary of the table for embedding.
        
        IMPORTANT: This summary is used for vector search. It must include:
        1. What the table contains
        2. SPECIFIC VALUES from each row to enable retrieval of specific data
        
        Example Output:
        "This table shows monthly installment amounts for different loan terms.
         For a 4-year term, the installment is 1,74,700 Taka.
         For a 15-year term, the installment is 27,650 Taka.
         For a 20-year term, the installment is 22,500 Taka."
        
        Args:
            markdown_table: The Markdown representation of the table
            source: Source file name for context
            table_data: Optional raw table data for value extraction
            
        Returns:
            Text summary with specific values for semantic matching
        """
        llm = self._get_llm()
        
        if llm is None:
            # Fallback: extract key information from table
            return self._generate_value_extraction_summary(markdown_table, source, table_data)
        
        try:
            prompt = f"""You are analyzing a table from a financial document. Your task is to create a searchable summary.

**CRITICAL REQUIREMENT:** The summary MUST include SPECIFIC VALUES from the table so that users can find exact data.

**Instructions:**
1. First, describe what the table contains (e.g., "This table lists installment amounts for different loan terms")
2. Then, enumerate KEY ROW VALUES in natural language:
   - Example: "For a 15-year term, the monthly installment is 27,650 Taka"
   - Example: "Agricultural loans have an interest rate of 7.5%"
3. Include all important numeric values with their contexts
4. Use natural language that matches how users might ask questions
5. Support both English and Bangla queries

**Source:** {source}

**Table:**
{markdown_table}

**Generate a comprehensive summary that includes specific values:**"""

            response = llm.invoke(prompt)
            summary = response.content if hasattr(response, 'content') else str(response)
            
            # Verify summary has enough content
            if len(summary.strip()) < 50:
                # Too short, use fallback
                return self._generate_value_extraction_summary(markdown_table, source, table_data)
            
            return summary.strip()
            
        except Exception as e:
            print(f"Warning: LLM summary generation failed: {e}")
            return self._generate_value_extraction_summary(markdown_table, source, table_data)
    
    def _generate_value_extraction_summary(
        self, 
        markdown_table: str, 
        source: str,
        table_data: List[List[str]] = None
    ) -> str:
        """
        Generate a detailed summary by extracting specific values from the table.
        This is used when LLM is not available or fails.
        
        Creates natural language sentences for each row to enable semantic matching.
        """
        if not table_data:
            # Parse from markdown if raw data not provided
            table_data = self._parse_markdown_to_data(markdown_table)
        
        if not table_data or len(table_data) < 2:
            return self._generate_fallback_summary(markdown_table, source)
        
        # Extract header
        headers = [self._clean_cell(h) for h in table_data[0]]
        
        # Build summary parts
        parts = []
        
        # Table description
        header_desc = ", ".join(h for h in headers if h)
        parts.append(f"Table from {source} containing: {header_desc}.")
        
        # Extract row values
        row_descriptions = []
        for row in table_data[1:]:  # Skip header
            cleaned_row = [self._clean_cell(c) for c in row]
            if not any(cleaned_row):
                continue
            
            # Create natural language description of this row
            row_parts = []
            for i, (header, value) in enumerate(zip(headers, cleaned_row)):
                if header and value:
                    row_parts.append(f"{header}: {value}")
            
            if row_parts:
                # First value as key, rest as description
                if len(cleaned_row) >= 2 and headers[0] and cleaned_row[0]:
                    key = cleaned_row[0]
                    values = []
                    for i in range(1, len(cleaned_row)):
                        if i < len(headers) and headers[i] and cleaned_row[i]:
                            values.append(f"{headers[i]} is {cleaned_row[i]}")
                    
                    if values:
                        row_descriptions.append(f"For {key}, {', '.join(values)}.")
                    else:
                        row_descriptions.append(f"Row: {', '.join(row_parts)}.")
        
        # Add row descriptions (limit to avoid too long summaries)
        if row_descriptions:
            parts.append("Specific values: " + " ".join(row_descriptions[:10]))
        
        return " ".join(parts)
    
    def _parse_markdown_to_data(self, markdown_table: str) -> List[List[str]]:
        """Parse markdown table back to 2D list."""
        lines = markdown_table.strip().split("\n")
        data = []
        
        for line in lines:
            line = line.strip()
            if not line or line.startswith("|--") or line.startswith("|-"):
                continue  # Skip separator lines
            
            # Split by | and clean
            cells = [c.strip() for c in line.split("|")]
            # Remove empty first and last from | at edges
            cells = [c for c in cells if c]
            
            if cells:
                data.append(cells)
        
        return data
    
    def _generate_fallback_summary(self, markdown_table: str, source: str) -> str:
        """Generate a basic summary without LLM."""
        lines = markdown_table.split("\n")
        
        # Extract header
        if lines:
            header_line = lines[0].replace("|", " ").strip()
            
            # Count rows (excluding header and separator)
            num_rows = len([l for l in lines if l.strip() and not l.startswith("|--")])
            
            summary = f"Table from {source} with columns: {header_line}. Contains {num_rows} rows of data."
            return summary
        
        return f"Table from {source}"
    
    def _detect_table_continuation(
        self, 
        prev_table: List[List[str]], 
        curr_table: List[List[str]]
    ) -> bool:
        """
        Detect if current table is a continuation of previous table.
        
        Checks for:
        - Same number of columns
        - Similar or missing header in current table
        """
        if not prev_table or not curr_table:
            return False
        
        prev_cols = len(prev_table[0]) if prev_table else 0
        curr_cols = len(curr_table[0]) if curr_table else 0
        
        # Same number of columns suggests continuation
        if prev_cols == curr_cols:
            # Check if first row of current table looks like data (not header)
            # This is a heuristic - headers often have different patterns
            prev_header = [str(c).lower() for c in prev_table[0]]
            curr_first = [str(c).lower() for c in curr_table[0]]
            
            # If first row matches previous header, it's likely a repeated header
            if prev_header == curr_first:
                return True
            
            # If first row looks like numeric data, might be continuation
            numeric_cells = sum(1 for c in curr_table[0] if str(c).replace(".", "").replace(",", "").isdigit())
            if numeric_cells > len(curr_table[0]) // 2:
                return True
        
        return False
    
    def extract_tables_from_pdf(
        self, 
        pdf_path: str,
        generate_summaries: bool = True
    ) -> List[ExtractedTable]:
        """
        Extract all tables from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            generate_summaries: If True, generate LLM summaries
            
        Returns:
            List of ExtractedTable objects
        """
        tables = []
        source = os.path.basename(pdf_path)
        
        print(f"Extracting tables from: {source}")
        
        try:
            with pdfplumber.open(pdf_path) as pdf:
                table_index = 0
                pending_table = None  # For multi-page table handling
                pending_pages = []
                
                for page_num, page in enumerate(pdf.pages, start=1):
                    page_tables = page.extract_tables()
                    
                    for pt in page_tables:
                        if not pt or not pt[0]:
                            continue
                        
                        # Check if this is a continuation of previous table
                        if pending_table and self._detect_table_continuation(pending_table, pt):
                            # Merge tables (skip repeated header)
                            if [str(c).lower() for c in pt[0]] == [str(c).lower() for c in pending_table[0]]:
                                pending_table.extend(pt[1:])
                            else:
                                pending_table.extend(pt)
                            pending_pages.append(page_num)
                        else:
                            # Save pending table if exists
                            if pending_table:
                                tables.append(self._create_extracted_table(
                                    pending_table,
                                    source,
                                    pending_pages,
                                    table_index,
                                    generate_summaries
                                ))
                                table_index += 1
                            
                            # Start new table
                            pending_table = pt
                            pending_pages = [page_num]
                
                # Don't forget the last pending table
                if pending_table:
                    tables.append(self._create_extracted_table(
                        pending_table,
                        source,
                        pending_pages,
                        table_index,
                        generate_summaries
                    ))
        
        except Exception as e:
            print(f"Error extracting tables from {pdf_path}: {e}")
        
        print(f"  Extracted {len(tables)} tables from {source}")
        return tables
    
    def _create_extracted_table(
        self,
        table_data: List[List[str]],
        source: str,
        page_numbers: List[int],
        table_index: int,
        generate_summaries: bool
    ) -> ExtractedTable:
        """Create an ExtractedTable object from raw table data."""
        
        # Convert to Markdown
        markdown = self._table_to_markdown(table_data)
        
        # Generate summary
        if generate_summaries:
            summary = self._generate_summary(markdown, source, table_data)
        else:
            summary = self._generate_value_extraction_summary(markdown, source, table_data)
        
        # Generate ID
        table_id = self._generate_table_id(source, page_numbers, table_index)
        
        return ExtractedTable(
            data=table_data,
            markdown=markdown,
            summary=summary,
            source=source,
            page_numbers=page_numbers,
            table_index=table_index,
            table_id=table_id
        )
    
    def tables_to_documents(
        self, 
        tables: List[ExtractedTable],
        use_summary_for_embedding: bool = True
    ) -> List[Document]:
        """
        Convert extracted tables to LangChain Documents.
        
        Args:
            tables: List of ExtractedTable objects
            use_summary_for_embedding: If True, page_content is summary.
                                       Full markdown stored in metadata.
        
        Returns:
            List of Document objects ready for embedding
        """
        return [table.to_document(use_summary_for_embedding) for table in tables]


class TableAwareDocumentProcessor:
    """Extends document processing to handle tables specially.
    
    - Regular text is processed normally (chunked)
    - Tables are kept intact and get LLM summaries
    """
    
    def __init__(self, llm=None):
        """
        Initialize the processor.
        
        Args:
            llm: LangChain LLM for table summaries
        """
        self.table_parser = TableParser(llm=llm)
    
    def process_pdf_with_tables(
        self,
        pdf_path: str,
        generate_summaries: bool = True
    ) -> Tuple[List[Document], List[Document]]:
        """
        Process a PDF, separating tables from regular text.
        
        Args:
            pdf_path: Path to PDF file
            generate_summaries: Generate LLM summaries for tables
            
        Returns:
            Tuple of (text_documents, table_documents)
        """
        from src.document_ingestion.document_processor import DocumentProcessor
        
        # Extract tables first
        tables = self.table_parser.extract_tables_from_pdf(
            pdf_path, 
            generate_summaries=generate_summaries
        )
        table_docs = self.table_parser.tables_to_documents(tables)
        
        # Process text normally
        doc_processor = DocumentProcessor()
        text_docs = doc_processor.load_documents_from_files([pdf_path])
        
        return text_docs, table_docs
    
    def get_table_documents_for_retrieval(
        self,
        tables: List[ExtractedTable]
    ) -> List[Document]:
        """
        Get table documents optimized for retrieval.
        
        Returns documents where:
        - page_content = summary (for embedding/search)
        - metadata.markdown_table = full table (for LLM context)
        """
        return self.table_parser.tables_to_documents(tables, use_summary_for_embedding=True)


def extract_tables_from_pdfs(
    pdf_paths: List[str],
    llm=None,
    generate_summaries: bool = True
) -> List[Document]:
    """
    Convenience function to extract tables from multiple PDFs.
    
    Args:
        pdf_paths: List of PDF file paths
        llm: LLM for summary generation
        generate_summaries: Whether to generate LLM summaries
        
    Returns:
        List of Document objects with table summaries as content
        and full Markdown tables in metadata
    """
    parser = TableParser(llm=llm)
    all_documents = []
    
    for pdf_path in pdf_paths:
        if os.path.exists(pdf_path) and pdf_path.lower().endswith('.pdf'):
            tables = parser.extract_tables_from_pdf(pdf_path, generate_summaries)
            docs = parser.tables_to_documents(tables)
            all_documents.extend(docs)
    
    return all_documents
