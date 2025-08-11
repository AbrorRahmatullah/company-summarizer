# Company Summarizer

Company Summarizer is a Python tool that reads a list of company names from a Google Sheet, gathers business information from the web, and generates concise company summaries using state-of-the-art AI models (Hugging Face Transformers). Summaries are written back to a new sheet for easy review.

## Features

- Reads company names from Google Sheets
- Gathers info from company websites, LinkedIn, Wikipedia, and web search
- Uses advanced AI models for summarization (BART, DistilBART, T5, Pegasus)
- Handles errors and provides fallback summaries
- Logs progress and errors for troubleshooting
- Easy setup with a sample config file

## Setup Instructions

1. **Clone this repository** and install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

2. **Google API Setup**:
    - Create a Google Service Account and download `credentials.json`
    - Share your Google Sheet with the service account email

3. **Create/Edit `config.json`**:
    - Run:
      ```bash
      python company_summarizer.py setup
      ```
    - Edit `config.json` to set your spreadsheet and sheet names

4. **Run the summarizer**:
    ```bash
    python company_summarizer.py
    ```

## Configuration

Edit `config.json` to customize:
- `spreadsheet_name`: Your Google Sheet name
- `input_sheet`: Sheet/tab with company names
- `output_sheet`: Where summaries will be written
- `summarization_model`: Choose from `facebook/bart-large-cnn`, `sshleifer/distilbart-cnn-12-6`, `t5-small`, `google/pegasus-xsum`
- `use_gpu`: Set to `false` if you don't have a GPU

## Example Google Sheet Structure

| Company Name      |
|-------------------|
| Apple             |
| Microsoft         |
| Google            |

## Output Example

| Company Name | Summary | Status | Processed At |
|--------------|---------|--------|--------------|
| Apple        | Apple is a leading global technology company known for its innovation in software, hardware, and digital services. | Success | 2024-06-01 12:34:56 |

## Troubleshooting

- Make sure your Google credentials and spreadsheet names are correct
- The first run may take time to download AI models
- Check `company_summarizer.log` for detailed logs

## License

MIT License