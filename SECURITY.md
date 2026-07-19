# Security and privacy

## Supported version

Security fixes are applied to the latest revision on the default branch.

## Reporting a vulnerability

Please report vulnerabilities privately to the repository owner instead of opening a public issue. Do not include real API keys, confidential PDFs, or full OCR output from sensitive documents.

## Document privacy

Local Docling processing stays on the machine. The optional Unlimited-OCR backend sends rendered page images to the configured remote service. Only use a service you trust and review its retention policy before processing private material.

Credentials must be supplied through environment variables. They are not written to pipeline manifests, and `.env`, key, and common credential files are ignored by Git.
