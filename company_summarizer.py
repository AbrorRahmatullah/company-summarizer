import gspread
from oauth2client.service_account import ServiceAccountCredentials
import requests
from bs4 import BeautifulSoup
import time
import logging
from datetime import datetime
from typing import List, Dict, Optional
import json
import re
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
import torch

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('company_summarizer.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class CompanySummarizer:
    def __init__(self, config_file: str = "config.json"):
        """
        Initialize the CompanySummarizer with configuration.
        
        Args:
            config_file (str): Path to configuration JSON file
        """
        self.config = self._load_config(config_file)
        self.gc = None
        self.summarizer = None
        self.tokenizer = None
        
        # Initialize Google Sheets client
        self._init_google_sheets()
        
        # Initialize AI model
        self._init_summarization_model()
    
    def _load_config(self, config_file: str) -> Dict:
        """Load configuration from JSON file."""
        try:
            with open(config_file, 'r') as f:
                return json.load(f)
        except FileNotFoundError:
            logger.warning(f"Config file {config_file} not found. Using default config.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict:
        """Return default configuration."""
        return {
            "google_credentials_file": "credentials.json",
            "spreadsheet_name": "Company List",
            "input_sheet": "Companies",
            "output_sheet": "Summaries",
            "company_column": "Company Name",
            "summarization_model": "facebook/bart-large-cnn",
            "fallback_models": [
                "sshleifer/distilbart-cnn-12-6",
                "t5-small",
                "google/pegasus-xsum"
            ],
            "batch_size": 10,
            "delay_between_requests": 1,
            "max_summary_length": 150,
            "min_summary_length": 50,
            "include_web_search": True,
            "use_gpu": True
        }
    
    def _init_google_sheets(self):
        """Initialize Google Sheets API client with better error handling."""
        try:
            import os
            
            # Check if credentials file exists
            creds_file = self.config['google_credentials_file']
            if not os.path.exists(creds_file):
                logger.error(f"Credentials file not found: {creds_file}")
                logger.info("Please ensure you have:")
                logger.info("1. Downloaded Google Service Account credentials")
                logger.info("2. Saved the file as 'credentials.json'")
                logger.info("3. Shared your Google Sheet with the service account email")
                raise FileNotFoundError(f"Credentials file '{creds_file}' not found")
            
            scope = [
                'https://spreadsheets.google.com/feeds',
                'https://www.googleapis.com/auth/drive'
            ]
            
            creds = ServiceAccountCredentials.from_json_keyfile_name(creds_file, scope)
            self.gc = gspread.authorize(creds)
            
            # Test connection by trying to access the spreadsheet
            try:
                spreadsheet = self.gc.open(self.config['spreadsheet_name'])
                logger.info(f"Successfully connected to spreadsheet: {self.config['spreadsheet_name']}")
                
                # Check if input sheet exists
                try:
                    worksheet = spreadsheet.worksheet(self.config['input_sheet'])
                    logger.info(f"Found input sheet: {self.config['input_sheet']}")
                except gspread.WorksheetNotFound:
                    logger.warning(f"Input sheet '{self.config['input_sheet']}' not found")
                    logger.info("Available sheets in spreadsheet:")
                    for sheet in spreadsheet.worksheets():
                        logger.info(f"  - {sheet.title}")
                    
            except gspread.SpreadsheetNotFound:
                logger.error(f"Spreadsheet '{self.config['spreadsheet_name']}' not found or not accessible")
                logger.info("Please ensure:")
                logger.info("1. Spreadsheet name is correct in config.json")
                logger.info("2. Sheet is shared with service account email (found in credentials.json)")
                logger.info("3. Service account has edit permissions")
                raise
            
            logger.info("Google Sheets API initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Google Sheets API: {e}")
            raise
    
    def _init_summarization_model(self):
        """Initialize Hugging Face summarization model with fallback options."""
        try:
            # Suppress NumPy warnings
            import warnings
            import os
            os.environ['PYTHONWARNINGS'] = 'ignore::UserWarning'
            warnings.filterwarnings('ignore', category=UserWarning)
            
            models_to_try = [self.config['summarization_model']] + self.config['fallback_models']
            
            # Determine device
            if self.config.get('use_gpu', True) and torch.cuda.is_available():
                device = 0
                logger.info("Using GPU for model inference")
            else:
                device = -1
                logger.info("Using CPU for model inference")
            
            for model_name in models_to_try:
                try:
                    logger.info(f"Attempting to load model: {model_name}")
                    
                    # Load model and tokenizer with error handling
                    self.summarizer = pipeline(
                        "summarization",
                        model=model_name,
                        device=device,
                        max_length=self.config['max_summary_length'],
                        min_length=self.config['min_summary_length'],
                        do_sample=False,
                        truncation=True
                    )
                    
                    # Load tokenizer separately for text preprocessing
                    from transformers import AutoTokenizer
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                    
                    logger.info(f"Successfully loaded model: {model_name}")
                    break
                    
                except Exception as e:
                    logger.warning(f"Failed to load model {model_name}: {e}")
                    continue
            
            if self.summarizer is None:
                logger.error("Failed to load any summarization model")
                logger.info("Troubleshooting steps:")
                logger.info("1. Check internet connection")
                logger.info("2. Install compatible NumPy: pip install 'numpy<2.0'")
                logger.info("3. Try CPU-only mode by setting use_gpu: false")
                raise Exception("Failed to load any summarization model")
                
        except Exception as e:
            logger.error(f"Model initialization error: {e}")
            raise
    
    def _preprocess_text(self, text: str, company_name: str) -> str:
        """
        Preprocess text for better summarization results.
        
        Args:
            text (str): Raw text to process
            company_name (str): Company name for context
            
        Returns:
            str: Preprocessed text
        """
        # Clean and format text
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Ensure company name is prominent at the beginning
        if not text.lower().startswith(company_name.lower()):
            text = f"{company_name}: {text}"
        
        # Add specific business context prompts for better summarization
        business_prompts = [
            f"What does {company_name} do?",
            f"Business description of {company_name}:",
            f"{company_name} company profile and main activities:"
        ]
        
        # Choose prompt based on text length
        if len(text) < 200:
            context = business_prompts[0]
        elif len(text) < 400:
            context = business_prompts[1]  
        else:
            context = business_prompts[2]
        
        text = f"{context} {text}"
        
        # Truncate if too long for the model
        if self.tokenizer:
            tokens = self.tokenizer.encode(text, truncation=True, max_length=1024)
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        
        return text
    
    def get_company_info_from_web(self, company_name: str) -> str:
        """
        Get company info with priority: Website > LinkedIn > Wikipedia > Template
        """
        if not self.config.get('include_web_search', True):
            return f"Company: {company_name}"
        
        try:
            # 1. About Website
            website_info = self._get_company_website_info(company_name)
            if website_info:
                logger.info(f"Using website info for {company_name}")
                return website_info

            # 2. About LinkedIn
            linkedin_info = self._get_company_info_from_linkedin(company_name)
            if linkedin_info:
                logger.info(f"Using LinkedIn info for {company_name}")
                return linkedin_info

            # 3. Wikipedia
            wiki_info = self._get_company_info_from_wikipedia(company_name)
            if wiki_info:
                logger.info(f"Using Wikipedia info for {company_name}")
                return wiki_info

            # 4. Default Template
            logger.info(f"Using default template for {company_name}")
            return self._get_enhanced_template(company_name)

        except Exception as e:
            logger.warning(f"Failed to get web info for {company_name}: {e}")
            return self._get_enhanced_template(company_name)

    def _search_company_info(self, company_name: str) -> str:
        """
        Search for company information using DuckDuckGo.
        
        Args:
            company_name (str): Company name to search
            
        Returns:
            str: Search results summary
        """
        try:
            import urllib.parse
            
            # Create search query
            query = f"{company_name} company business what does"
            encoded_query = urllib.parse.quote_plus(query)
            
            # Use DuckDuckGo instant answer API (free)
            search_url = f"https://api.duckduckgo.com/?q={encoded_query}&format=json&no_redirect=1&skip_disambig=1"
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(search_url, headers=headers, timeout=10)
            response.raise_for_status()
            
            data = response.json()
            
            # Extract relevant information
            info_parts = []
            
            # Abstract (main description)
            if data.get('Abstract'):
                info_parts.append(data['Abstract'])
            
            # Infobox data
            if data.get('Infobox'):
                infobox = data['Infobox']
                for item in infobox.get('content', []):
                    if item.get('label') and item.get('value'):
                        info_parts.append(f"{item['label']}: {item['value']}")
            
            # Related topics
            if data.get('RelatedTopics'):
                for topic in data['RelatedTopics'][:2]:  # Limit to 2 topics
                    if topic.get('Text'):
                        info_parts.append(topic['Text'])
            
            if info_parts:
                return f"{company_name}: " + " ".join(info_parts)
            
        except Exception as e:
            logger.debug(f"DuckDuckGo search failed for {company_name}: {e}")
        
        return ""
    
    def _get_company_website_info(self, company_name: str) -> str:
        """
        Try to get information from company website.
        
        Args:
            company_name (str): Company name
            
        Returns:
            str: Website information
        """
        try:
            # Common website patterns
            possible_urls = [
                f"https://www.{company_name.lower().replace(' ', '').replace('inc', '').replace('corp', '').replace('ltd', '').replace('llc', '')}.com",
                f"https://{company_name.lower().replace(' ', '').replace('inc', '').replace('corp', '').replace('ltd', '').replace('llc', '')}.com",
            ]
            
            # For well-known companies, use direct URLs
            known_companies = {
                'apple inc': 'https://www.apple.com',
                'apple': 'https://www.apple.com',
                'microsoft corp': 'https://www.microsoft.com',
                'microsoft': 'https://www.microsoft.com',
                'google llc': 'https://about.google',
                'google': 'https://about.google',
                'amazon': 'https://www.amazon.com',
                'facebook': 'https://about.facebook.com',
                'meta': 'https://about.meta.com',
                'tesla': 'https://www.tesla.com',
                'netflix': 'https://about.netflix.com',
                'twitter': 'https://about.twitter.com',
                'linkedin': 'https://about.linkedin.com',
                'uber': 'https://www.uber.com',
                'airbnb': 'https://www.airbnb.com'
            }
            
            company_key = company_name.lower().strip()
            if company_key in known_companies:
                possible_urls = [known_companies[company_key]] + possible_urls
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            for url in possible_urls[:2]:  # Try only first 2 URLs
                try:
                    response = requests.get(url, headers=headers, timeout=5)
                    if response.status_code == 200:
                        soup = BeautifulSoup(response.text, 'html.parser')
                        
                        # Extract meta description
                        meta_desc = soup.find('meta', attrs={'name': 'description'})
                        if meta_desc and meta_desc.get('content'):
                            content = meta_desc['content'].strip()
                            if len(content) > 50:  # Only use if substantial
                                return f"{company_name} website: {content}"
                        
                        # Try to find about section
                        about_text = ""
                        for selector in ['[class*="about"]', '[class*="mission"]', '[class*="company"]']:
                            elements = soup.select(selector)
                            for element in elements[:2]:
                                text = element.get_text(strip=True)
                                if 50 < len(text) < 500:
                                    about_text = text
                                    break
                            if about_text:
                                break
                        
                        if about_text:
                            return f"{company_name} description: {about_text[:300]}"
                        
                except Exception:
                    continue
            
        except Exception as e:
            logger.debug(f"Website scraping failed for {company_name}: {e}")
        
        return ""

    def _get_company_info_from_linkedin(self, company_name: str) -> str:
        """
        Try to get 'About' section from LinkedIn company page.
        """
        try:
            import urllib.parse
            search_query = urllib.parse.quote_plus(f"{company_name} site:linkedin.com/company")
            search_url = f"https://duckduckgo.com/html/?q={search_query}"

            headers = {
                "User-Agent": "Mozilla/5.0"
            }
            search_resp = requests.get(search_url, headers=headers, timeout=8)
            if search_resp.status_code != 200:
                return ""

            soup = BeautifulSoup(search_resp.text, "html.parser")
            linkedin_links = [
                a["href"] for a in soup.find_all("a", href=True)
                if "linkedin.com/company" in a["href"]
            ]
            if not linkedin_links:
                return ""

            # Ambil link pertama
            linkedin_url = linkedin_links[0]
            resp = requests.get(linkedin_url, headers=headers, timeout=8)
            if resp.status_code != 200:
                return ""

            page_soup = BeautifulSoup(resp.text, "html.parser")

            # Cari bagian "About" di LinkedIn
            about_section = page_soup.find("section", {"class": "about"})
            if not about_section:
                about_section = page_soup.find("div", string=lambda t: t and "About" in t)

            if about_section:
                text = about_section.get_text(separator=" ", strip=True)
                if len(text) > 50:
                    return f"{company_name} LinkedIn: {text}"

        except Exception as e:
            logger.debug(f"LinkedIn fetch failed for {company_name}: {e}")

        return ""

    def _get_company_info_from_wikipedia(self, company_name: str) -> str:
            """
            Get company information from Wikipedia API.
            """
            try:
                import urllib.parse
                encoded_name = urllib.parse.quote(company_name)
                url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded_name}"
                
                headers = {"User-Agent": "Mozilla/5.0"}
                response = requests.get(url, headers=headers, timeout=8)
                
                if response.status_code == 200:
                    data = response.json()
                    if 'extract' in data and data['extract']:
                        return f"{company_name}: {data['extract']}"
            except Exception as e:
                logger.debug(f"Wikipedia fetch failed for {company_name}: {e}")
            return ""

    def _get_enhanced_template(self, company_name: str) -> str:
        """
        Get enhanced template with company-specific context.
        """
        industry_context = ""
        name_lower = company_name.lower()

        if any(term in name_lower for term in ['apple', 'microsoft', 'google', 'amazon', 'facebook', 'meta', 'tesla']):
            industry_context = "is a leading global technology company known for its innovation in software, hardware, and digital services"
        elif any(term in name_lower for term in ['tech', 'software', 'systems', 'digital', 'data']):
            industry_context = "is a technology company developing cutting-edge software solutions and digital platforms"
        elif any(term in name_lower for term in ['consulting', 'advisory', 'services']):
            industry_context = "is a professional services firm offering consulting, advisory, and strategic business solutions"
        elif any(term in name_lower for term in ['financial', 'bank', 'investment', 'capital']):
            industry_context = "is a financial services company providing banking, investment, and capital management solutions"
        elif any(term in name_lower for term in ['health', 'medical', 'pharma', 'biotech']):
            industry_context = "is a healthcare organization delivering medical products, pharmaceutical solutions, and health services"
        elif any(term in name_lower for term in ['manufacturing', 'industrial', 'engineering']):
            industry_context = "is a manufacturing and engineering company producing industrial-grade products for global markets"
        elif any(term in name_lower for term in ['retail', 'store', 'commerce']):
            industry_context = "is a retail company engaged in global commerce and consumer product distribution"
        else:
            industry_context = "is an established business providing products and services in its respective industry"

        return f"{company_name} {industry_context}, with a focus on delivering value to customers and stakeholders through continuous innovation and strategic market presence."
    
    def generate_company_summary(self, company_name: str, company_info: str) -> str:
        """
        Generate company summary using Hugging Face Transformers.
        
        Args:
            company_name (str): Name of the company
            company_info (str): Raw company information
            
        Returns:
            str: AI-generated summary
        """
        try:
            # Preprocess text for better results
            processed_text = self._preprocess_text(company_info, company_name)
            
            # Use different parameters based on input length for better results
            input_length = len(processed_text)
            
            if input_length < 200:
                # Short input - be more creative
                max_len = min(100, self.config['max_summary_length'])
                min_len = min(30, self.config['min_summary_length'])
                do_sample = True
                temperature = 0.7
            else:
                # Longer input - be more extractive  
                max_len = self.config['max_summary_length']
                min_len = self.config['min_summary_length']
                do_sample = False
                temperature = None
            
            # Generate summary with optimized parameters
            summary_params = {
                'max_length': max_len,
                'min_length': min_len,
                'do_sample': do_sample,
                'truncation': True
            }
            
            if do_sample and temperature:
                summary_params['temperature'] = temperature
            
            summary_result = self.summarizer(processed_text, **summary_params)
            summary = summary_result[0]['summary_text']
            
            # Post-process summary
            summary = self._postprocess_summary(summary, company_name)
            
            logger.info(f"Generated summary for {company_name} (input: {input_length} chars)")
            return summary
            
        except Exception as e:
            logger.error(f"Summarization error for {company_name}: {e}")
            return f"Unable to generate detailed summary for {company_name}. {self._get_fallback_summary(company_name)}"
    
    def _get_fallback_summary(self, company_name: str) -> str:
        """
        Generate a basic fallback summary when AI summarization fails.
        
        Args:
            company_name (str): Company name
            
        Returns:
            str: Fallback summary
        """
        name_lower = company_name.lower()
        
        # Provide industry-specific fallback based on company name
        if any(term in name_lower for term in ['apple', 'microsoft', 'google', 'amazon', 'facebook', 'meta']):
            return f"{company_name} is a major technology company providing digital products and services globally."
        elif any(term in name_lower for term in ['tech', 'software', 'digital', 'systems']):
            return f"{company_name} is a technology company that develops software solutions and digital services for businesses and consumers."
        elif any(term in name_lower for term in ['consulting', 'advisory', 'services']):
            return f"{company_name} is a professional services firm providing consulting and advisory services to clients across various industries."
        elif any(term in name_lower for term in ['financial', 'bank', 'investment']):
            return f"{company_name} is a financial services company offering banking, investment, and financial solutions to customers."
        elif any(term in name_lower for term in ['health', 'medical', 'pharma']):
            return f"{company_name} operates in the healthcare sector, providing medical products, services, or pharmaceutical solutions."
        elif any(term in name_lower for term in ['manufacturing', 'industrial']):
            return f"{company_name} is a manufacturing company that produces industrial products and solutions for various markets."
        else:
            return f"{company_name} is an established company operating in its respective industry, providing products and services to customers."
    
    def _postprocess_summary(self, summary: str, company_name: str) -> str:
        """
        Post-process the generated summary for better quality.
        
        Args:
            summary (str): Raw summary from model
            company_name (str): Company name
            
        Returns:
            str: Improved summary
        """
        # Clean up the summary
        summary = summary.strip()
        
        # Ensure company name is mentioned
        if company_name.lower() not in summary.lower():
            summary = f"{company_name} is a company. {summary}"
        
        # Remove redundant phrases common in model outputs
        redundant_phrases = [
            "Business summary for",
            "The company is a company that",
            "This is a business that"
        ]
        
        for phrase in redundant_phrases:
            summary = re.sub(phrase, "", summary, flags=re.IGNORECASE)
        
        # Clean up spacing and formatting
        summary = re.sub(r'\s+', ' ', summary).strip()
        
        # Ensure proper sentence structure
        if not summary.endswith('.'):
            summary += '.'
        
        # Capitalize first letter
        if summary:
            summary = summary[0].upper() + summary[1:]
        
        return summary
    
    def read_companies_from_sheet(self) -> List[str]:
        """
        Read company names from Google Sheet with better error handling.
        
        Returns:
            List[str]: List of company names
        """
        try:
            spreadsheet = self.gc.open(self.config['spreadsheet_name'])
            
            # Try to get the specified worksheet
            try:
                worksheet = spreadsheet.worksheet(self.config['input_sheet'])
            except gspread.WorksheetNotFound:
                logger.error(f"Worksheet '{self.config['input_sheet']}' not found")
                logger.info("Available worksheets:")
                for sheet in spreadsheet.worksheets():
                    logger.info(f"  - {sheet.title}")
                
                # Try to use the first worksheet as fallback
                worksheet = spreadsheet.get_worksheet(0)
                logger.info(f"Using first worksheet as fallback: {worksheet.title}")
            
            # Get all values from the first column (assuming company names are in column A)
            try:
                all_values = worksheet.col_values(1)
                if not all_values:
                    logger.warning("No data found in first column")
                    return []
                
                # Skip header row and filter empty cells
                companies = [company.strip() for company in all_values[1:] if company.strip()]
                
                if not companies:
                    logger.warning("No company names found after filtering empty cells")
                    logger.info("Sheet structure:")
                    logger.info(f"  - Total rows with data: {len(all_values)}")
                    logger.info(f"  - Header: {all_values[0] if all_values else 'None'}")
                    return []
                
                logger.info(f"Read {len(companies)} companies from sheet")
                logger.info(f"Sample companies: {companies[:3]}{'...' if len(companies) > 3 else ''}")
                return companies
                
            except Exception as e:
                logger.error(f"Error reading data from worksheet: {e}")
                logger.info("Please ensure:")
                logger.info("1. Company names are in column A")
                logger.info("2. First row contains headers")
                logger.info("3. Data starts from row 2")
                raise
            
        except gspread.SpreadsheetNotFound:
            logger.error(f"Spreadsheet '{self.config['spreadsheet_name']}' not found")
            raise
        except Exception as e:
            logger.error(f"Failed to read companies from sheet: {e}")
            raise
    
    def write_summaries_to_sheet(self, summaries: List[Dict]):
        """
        Write summaries to a new tab in Google Sheet.
        
        Args:
            summaries (List[Dict]): List of summary dictionaries
        """
        try:
            spreadsheet = self.gc.open(self.config['spreadsheet_name'])
            
            # Create or clear output sheet
            try:
                worksheet = spreadsheet.worksheet(self.config['output_sheet'])
                worksheet.clear()
            except gspread.WorksheetNotFound:
                worksheet = spreadsheet.add_worksheet(
                    title=self.config['output_sheet'],
                    rows=len(summaries) + 10,
                    cols=4
                )
            
            # Prepare data with headers
            headers = ['Company Name', 'Summary', 'Status', 'Processed At']
            data = [headers]
            
            for summary in summaries:
                data.append([
                    summary['company'],
                    summary['summary'],
                    summary['status'],
                    summary['timestamp']
                ])
            
            # Write all data at once for efficiency
            worksheet.update('A1', data)
            
            # Format headers
            worksheet.format('A1:D1', {
                'textFormat': {'bold': True},
                'backgroundColor': {'red': 0.9, 'green': 0.9, 'blue': 0.9}
            })
            
            logger.info(f"Written {len(summaries)} summaries to sheet")
            
        except Exception as e:
            logger.error(f"Failed to write summaries to sheet: {e}")
            raise
    
    def process_companies(self) -> List[Dict]:
        """
        Main processing function to summarize all companies.
        
        Returns:
            List[Dict]: List of processed summaries
        """
        companies = self.read_companies_from_sheet()
        summaries = []
        
        logger.info(f"Starting to process {len(companies)} companies")
        
        for i, company in enumerate(companies, 1):
            try:
                logger.info(f"Processing {i}/{len(companies)}: {company}")
                
                # Get company information
                company_info = self.get_company_info_from_web(company)
                
                # Generate summary using Hugging Face model
                summary = self.generate_company_summary(company, company_info)
                
                summaries.append({
                    'company': company,
                    'summary': summary,
                    'status': 'Success',
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                })
                
                # Rate limiting
                time.sleep(self.config.get('delay_between_requests', 1))
                
            except Exception as e:
                logger.error(f"Error processing {company}: {e}")
                summaries.append({
                    'company': company,
                    'summary': f"Error: {str(e)}",
                    'status': 'Error',
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                })
        
        return summaries
    
    def run(self):
        """Execute the complete company summarization process."""
        try:
            logger.info("Starting Company Summarizer")
            summaries = self.process_companies()
            self.write_summaries_to_sheet(summaries)
            
            success_count = sum(1 for s in summaries if s['status'] == 'Success')
            logger.info(f"Completed! Successfully processed {success_count}/{len(summaries)} companies")
            
        except Exception as e:
            logger.error(f"Fatal error in main process: {e}")
            raise

def create_sample_config():
    """Create a sample configuration file."""
    config = {
        "google_credentials_file": "credentials.json",
        "spreadsheet_name": "Company List",
        "input_sheet": "Companies",
        "output_sheet": "Summaries",
        "company_column": "Company Name",
        "summarization_model": "facebook/bart-large-cnn",
        "fallback_models": [
            "sshleifer/distilbart-cnn-12-6",
            "t5-small",
            "google/pegasus-xsum"
        ],
        "batch_size": 10,
        "delay_between_requests": 1,
        "max_summary_length": 150,
        "min_summary_length": 50,
        "include_web_search": True,
        "use_gpu": True
    }
    
    with open('config.json', 'w') as f:
        json.dump(config, f, indent=4)
    
    print("Sample config.json created!")
    print("\nSetup Instructions:")
    print("1. Get Google Service Account credentials and save as 'credentials.json'")
    print("2. Update spreadsheet_name in config.json")
    print("3. First run will download AI model (~1.6GB)")
    print("4. Run: python company_summarizer.py")
    print("\nModel Options:")
    print("- facebook/bart-large-cnn (Best quality, ~1.6GB)")
    print("- sshleifer/distilbart-cnn-12-6 (Faster, ~400MB)")  
    print("- t5-small (Smallest, ~240MB)")
    print("- google/pegasus-xsum (Good for short summaries, ~2.3GB)")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "setup":
        create_sample_config()
    else:
        try:
            summarizer = CompanySummarizer()
            summarizer.run()
        except Exception as e:
            logger.error(f"Application failed: {e}")
            sys.exit(1)