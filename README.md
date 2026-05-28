# msme-accounting-automation
AI-powered accounting automation prototype for MSME invoices, OCR extraction, GST validation, and dashboard workflows.

## Overview

This project is split into two parts:

- `backend/` – FastAPI service for upload, OCR, classification, extraction, and future validation/storage APIs
- `Frontend/` – React + Vite app that guides the user through a 4-step document processing workflow

The current pipeline is designed for Indian accounting documents such as:

- GST invoices
- Purchase bills
- Expense receipts
- Utility bills
- Credit notes
- Debit notes

## Current Workflow

1. Upload a document
2. Run OCR on the uploaded file
3. Classify the document type
4. Extract structured fields
5. Validate extracted data
6. Submit the result to the dashboard

In the current codebase:

- Upload, OCR, classification, and extraction are implemented
- Validation is partially stubbed on the backend and falls back to a mock response in the frontend
- Database persistence and document listing APIs are still placeholders

## Features

### Backend
- FastAPI API with CORS enabled
- Image normalization before OCR
- Google Cloud Vision OCR integration
- Rule-based + zero-shot document classification
- LayoutLMv3-style field extraction pipeline
- Regex fallback extraction for low-confidence fields
- Coordinate-based line item parsing for invoice tables
- Experimental LayoutLLM test inference endpoint

### Frontend
- Multi-step upload and review workflow
- OCR preview/debug viewer
- Classification review with confidence display
- Extracted field review
- Editable validation screen
- Animated React UI built with Vite, TypeScript, Radix UI, and Framer Motion

## Tech Stack

### Frontend
- React
- TypeScript
- Vite
- Framer Motion
- Radix UI
- Lucide Icons

### Backend
- FastAPI
- Pydantic
- httpx
- Pillow
- Transformers
- Torch

### AI / ML
- Google Cloud Vision API for OCR
- Zero-shot NLP classifier for ambiguous documents
- LayoutLMv3-based extraction pipeline
- Experimental LLM-assisted field extraction flow

## Project Structure

```text

├── backend/
│   ├── main.py
│   ├── config.py
│   ├── requirements.txt
│   ├── models/
│   ├── routers/
│   ├── services/
│   ├── utils/
│   └── tests/
├── Frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.ts
└── layoutLM model/
    ├── training scripts
    ├── evaluation scripts
    └── trained model artifacts
