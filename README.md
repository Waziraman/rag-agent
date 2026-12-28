# HR assistant with RAG

The project for week 9 of the FDE Program. We build an assistant that answers employees' questions from a company's own policy documents, shows where each answer came from, and says so when the documents don't have the answer.

## The company

Zarqan Logistics is a made-up delivery company in Pakistan with about 640 staff. Its people, rules and amounts are invented for teaching. They aren't legal advice or a template for real policies.

## What's here

| Path | What's in it |
| --- | --- |
| `documents/` | 32 HR documents, 25 in Markdown and 7 in PDF: policies, guides, site rules, forms and an FAQ |
| `pdf-source/` | The text the PDFs are made from. Don't import it into the assistant. |
| `build_pdfs.py` | Makes the PDFs again after a change in `pdf-source/`: `uv run build_pdfs.py`. It needs Google Chrome, and its path is set for macOS. |

Two documents are marked confidential. They're made up too, and they're here so that we can teach the assistant who may see what.
