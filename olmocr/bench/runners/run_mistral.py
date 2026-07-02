import base64
import os
import tempfile

from pypdf import PdfReader, PdfWriter


def run_mistral(pdf_path: str, page_num: int = 1) -> str:
    """
    Convert page of a PDF file to markdown using the mistral OCR api
    https://docs.mistral.ai/capabilities/document/

    Environment:
        MISTRAL_API_KEY       required. API key (direct Mistral, or the Azure
                              Foundry deployment key when provider is "azure").
        MISTRAL_OCR_PROVIDER  "mistral" (default) uses the direct Mistral API;
                              "azure" uses a Mistral OCR model deployed on Azure
                              AI Foundry (the SDK's MistralAzure client).
        MISTRAL_API_ENDPOINT  required when provider is "azure": the Foundry
                              endpoint URL (https://<resource>.services.ai.azure.com).
        MISTRAL_OCR_MODEL     optional model override (defaults: mistral-ocr-2503
                              for direct, mistral-ocr-4-0 for azure).

    Args:
        pdf_path (str): The local path to the PDF file.

    Returns:
        str: The OCR result in markdown format.
    """
    if not os.getenv("MISTRAL_API_KEY"):
        raise SystemExit("You must specify an MISTRAL_API_KEY")

    api_key = os.environ["MISTRAL_API_KEY"]
    provider = os.getenv("MISTRAL_OCR_PROVIDER", "mistral").lower()
    if provider == "azure":
        # Mistral OCR on Azure AI Foundry (different OCR route + api-version).
        from mistralai.azure.client import MistralAzure

        endpoint = os.getenv("MISTRAL_API_ENDPOINT")
        if not endpoint:
            raise SystemExit("MISTRAL_OCR_PROVIDER=azure requires MISTRAL_API_ENDPOINT")
        client = MistralAzure(server_url=endpoint.rstrip("/"), api_key=api_key)
        model = os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-4-0")
    else:
        from mistralai.client import Mistral

        client = Mistral(api_key=api_key)
        model = os.getenv("MISTRAL_OCR_MODEL", "mistral-ocr-2503")

    if page_num > 0:  # If a specific page is requested
        reader = PdfReader(pdf_path)

        # Check if the requested page exists
        if page_num > len(reader.pages):
            raise ValueError(f"Page {page_num} does not exist in the PDF. PDF has {len(reader.pages)} pages.")

        # Create a new PDF with just the requested page
        writer = PdfWriter()
        # pypdf uses 0-based indexing, so subtract 1 from page_num
        writer.add_page(reader.pages[page_num - 1])

        # Save the extracted page to a temporary file
        temp_file = tempfile.NamedTemporaryFile(suffix=".pdf", delete=False)
        temp_file.close()  # Close the file but keep the name

        with open(temp_file.name, "wb") as output_pdf:
            writer.write(output_pdf)

        pdf_to_process = temp_file.name
    else:
        pdf_to_process = pdf_path

    try:
        with open(pdf_to_process, "rb") as pf:
            b64 = base64.b64encode(pf.read()).decode()

        ocr_response = client.ocr.process(
            model=model,
            document={
                "type": "document_url",
                "document_url": f"data:application/pdf;base64,{b64}",
            },
            extract_header=False,
            extract_footer=False,
        )

        return ocr_response.pages[0].markdown
    finally:
        # Clean up the temporary file if it was created
        if temp_file and os.path.exists(temp_file.name):
            os.unlink(temp_file.name)
