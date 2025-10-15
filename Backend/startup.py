from openai import OpenAI
from pdf2image import convert_from_path
import os
import base64
from google import generativeai as genai


gemini_api_key = 'AIzaSyDThBJV3CPY9AElQCYkrfMwC2dvYq2Ca1U'
openai_api_key = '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'
# client = OpenAI(api_key=gemini_api_key)
# client = genai.configure(api_key=gemini_api_key)

_prompt = \
"""
*Optimized Prompt:*

You are a proficient data analyst especially in the medical field specializing in extracting and processing tabular data from various document formats, particularly PDFs. 
Your expertise includes accurately identifying, organizing, and representing data for analysis.

*Task:* Extract all tabular data from the provided PDF document and present it in a structured format. 
        Please upload the PDF file or specify its source.

*Output Requirements:*
- The extracted data should be formatted as a clean table, preferably in CSV or Excel format.
- Ensure that all rows and columns from the original tables are accurately represented.
- Include all relevant headers and footers that are integral to the table structure.
- If the PDF contains multiple tables, clearly label and differentiate each table in your output.

*Guidelines:*
- Focus exclusively on tabular data; do not include non-tabular elements such as images or extraneous text.
- Maintain continuity and completeness for tables that span multiple pages, ensuring that all data is included.
- Strive to preserve the original formatting as much as possible to enhance readability.
- Consider Telugu language nuances if the document is in Telugu, ensuring accurate representation of characters and symbols.

*Example:* If the PDF includes a table with columns titled "Date," "Product," "Quantity," and "Price," ensure these headers are present in the final output.

Please proceed with the extraction and submit the finished file in your chosen format.
"""

# def extract_tables_from_pdf(pdf_path: str):
#     response = client.responses.create(
#         model='gpt-5', 
#         input=_prompt, 
#         # files=[pdf_path]
#     )
#     return response.output_text

prompt_one = 'You are an OCR Processing Assistant. \
              Your Job is to extract all the data from the given JPEG, PNG or PDF file.'

# def extract_tables_from_pdf(pdf_path: str):
# def extract_text_from_images(image_path: str):
#     response = client.responses.create(
#         model='gpt-5', 
#         messages=[
#             {'role': 'system', 
#              'content': prompt_one}, 
#              {'role': 'user', 
#               'content': 'Task : Extract all the data from this {image_path} file.'}
#         ]
#     )
#     return response.output_text

used_models = ['gpt-5', 'gpt-4o-mini', 'gpt-4o', 'gpt-4.1', 'gpt-3.5-turbo', 'gpt-3.5-turbo-16k', 
               'gemini-2.5-pro', 'gemini-2.5-flash', 'gemini-2.5-flash-lite']
# _prompt = [{'role': 'system', 
#             'content': prompt_one}, 
#             {'role': 'user', 
#             # 'content': 'Task: Extract all the data from this %s file', 
#             'content': base64.b64encode(open('%s', 'rb').read()).decode('utf-8')}]

def extract_text_from_images(image_path: str, model_name: str = 'PP-OCRv5'):
    # print(model_name.find('gemini'))
    if 'gemini' in model_name:
        final_prompt = \
            prompt_one + '\n Task: Extract the tabular data from this file with data %s.' % (open(image_path, mode='rb').read())
        genai.configure(api_key=gemini_api_key)
        _model = genai.GenerativeModel(model_name)
        _response = _model.generate_content(
            final_prompt
        )
        return _response.text
    
    elif 'gpt' in model_name:
        _client = OpenAI(api_key=openai_api_key)
        _response = _client.chat.completions.create(
            model=model_name, 
            messages=[
                {'role': 'system', 
                'content': prompt_one}, 
                {'role': 'user', 
                'content': 'Task: Extract all the data from this %s file' % (image_path), 
                'content': base64.b64encode(open(image_path, "rb").read()).decode('utf-8')}
            ], 
            temperature=0.05, 
            top_p=0.98, 
            max_tokens=10000, 
            frequency_penalty=0.00005, 
            presence_penalty=0.00005
        )
        return _response.choices[0].message.content
    
    elif model_name == 'PP-OCRv5':
        print('Using PaddleOCR Model')
        from paddleocr import TextDetection, PaddleOCR


        _ocr = PaddleOCR(
            text_detection_model_name='PP-OCRv5_server_det', 
            text_recognition_model_name='PP-OCRv5_server_rec', 
            use_doc_orientation_classify=False, 
            use_doc_unwarping=False, 
            use_textline_orientation=False
        )
        _result = _ocr.predict(image_path)
        print(_result)

    elif model_name == 'xgen-7b-8k-inst':
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from string import Template


        print(Template('Using "$__model" Model').substitute(__model=model_name))
        # _tokenizer = AutoTokenizer.from_pretrained('Salesforce/xgen-7b-8k-inst', trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained('Salesforce/xgen-7b-8k-inst', torch_dtype=torch.bfloat16)
        _header = (
            """
            A chat between a curious user and an artificial intelligence assistant.
            The assistant gives helpful, detailed and polite answers to the user's questions.
            """
        )
        _prompt = \
        """
        User: You are an OCR Processing Assistant. Your job is to extract all the tabular data from the 
        given JPEG, PNG or PDF file.
        Input: %s
        """ % (image_path)
        # _tokenizer.pad_token = _tokenizer.eos_token
        # model.config.pad_token_id = _tokenizer.pad_token_id
        # _inputs = _tokenizer(_header + _prompt, return_tensors='pt')
        _sample = model.generate(
                                 model,
                                 _header + _prompt, 
                                 max_new_tokens=2048, 
                                 do_sample=True, 
                                 top_k=0.92, 
                                #  eos_token_id=50256, 
                                 )
        print(_sample)
    elif model_name == 'Qwen':
        from transformers import AutoModelForCausalLM, AutoTokenizer
        import torch


        _tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen-7B', trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen-7B', torch_dtype=torch.bfloat16, trust_remote_code=True)
        ...
    elif model_name == 'Groq':
        from openai import OpenAI
        import os


        print(os.environ.get('GROQ_API_Key'))
        _prompt = \
        """
        You are an OCR Processing (both Pre and Post) Expert. Your job is to extract all the Images, Text, Charts, Tables... from the given PDFs, JPEGs...files.
        Task: Extract all the tabular data from this %s file
        """ % (image_path)
        _client = OpenAI(api_key=os.environ.get('GROQ_API_Key'), 
                         base_url='https://api.groq.com/v1')
        _response = _client.chat.completions.create(
            model='openai/gpt-oss-20b', 
            input=_prompt
        )
        return _response
    
    elif model_name == 'cognitivecomputations':
        from openai import OpenAI


        print('Using "cognitivecomputations" model')
        with open('/home/nikhilmanvesh/openrouter_ai_key.txt', mode='r') as f:
            _api_key = f.readlines()[0].replace('\n', '')
        print('api_key -> ', _api_key)
        _client = OpenAI(
            base_url='https://openrouter.ai/api/v1', 
            api_key=_api_key
        )
        available_models_list = [model_data.id for model_data in _client.models.list().data]
        print('available_models_list', available_models_list)
        available_free_models_list = [_model_name for _model_name in available_models_list if 'free' in _model_name]
        print('available_free_models_list', available_free_models_list)
        # _model = 'cognitivecomputations/dolphin3.0-r1-mistral-24b:free'
        # _model = 'cognitivecomputations/dolphin3.0-r1-mistral-24b:free'
        # _model = 'mistralai/mistral-7b-instruct:free'
        # _model = 'mistralai/mistral-nemo:free'
        # _model = 'alibaba/tongyi-deepresearch-30b-a3b:free'
        _model = 'meituan/longcat-flash-chat:free'

        # _completions = _client.chat.completions.create(
        #     model=_model, 
        #     messages=[
        #         {
        #             'role': 'user', 
        #             'content': \
        #             """
        #             You are an OCR Processing expert having expertise in extracting text and tabular data from
        #             PDFs, JPEGs, PNGs, xlsx, csv, etc. files. 
        #             You can pre-process and post-process any complex files by converting the data from it accurately into human readable format. 
        #             (Whether it can be an Invoice, Medical Report, Bank Statement, Financial Report, etc.)
        #             """,
        #             'task': 'Extract all the tabular data from this %s file' % (image_path)
        #         }
        #     ]
        # )
        with open(image_path, mode='rb') as f:
            _image_data = f.read()
        for available_free_model in available_free_models_list:
            try:
                    _completions = _client.chat.completions.create(
                        model=available_free_model,  
                        messages=[
                            {
                                'role': 'system', 
                                'content': \
                                """
                                You are an OCR Processing expert having expertise in extracting text and tabular data from
                                PDFs, JPEGs, PNGs, xlsx, csv, etc. files. 
                                You can pre-process and post-process any complex files by converting the data from it accurately into human readable format. 
                                (Whether it can be an Invoice, Medical Report, Bank Statement, Financial Report, etc.)
                                """,
                                'role': 'user', 
                                'task': 'Extract all the tabular data from this %s file' % (image_path), 
                                'content': base64.b64encode(_image_data).decode('utf-8')
                            }
                        ]
                    )
            except Exception as ex:
                print('Exception ---> ', ex)
            
            # _completions = _client.chat.complete(
            #     model=_model, 
            #     messages=[
            #         {
            #             'Role': 'user', 
            #             'Content': \
            #             """
            #             You are an OCR Processing expert having expertise in extracting text and tabular data from
            #             PDFs, JPEGs, PNGs, xlsx, csv, etc. files. 
            #             You can pre-process and post-process any complex files by converting the data from it accurately into human readable format. 
            #             (Whether it can be an Invoice, Medical Report, Bank Statement, Financial Report, etc.)
            #             """,
            #             'Task': 'Extract all the tabular data from this %s file' % (image_path)
            #         }
            #     ]
            # )

            # return _completions.choices[0].message.content
            # return _completions.choices[0].message
            else:
                return _completions



# extract_tables_from_pdf('TestFiles/232717.pdf')

def image_to_text_extraction(image_path: str):
    ...

def pdf_to_image_conversion(pdf_path: str):
    # OCR Model
    print(os.getcwd())
    # temp_output_dir = os.path.join(os.getcwd(), '/OutputFolder')
    # temp_output_dir = os.getcwd() + '/OutputFolder'
    temp_output_dir = '/'.join(os.getcwd().split('/')[: : -1][1: ][: : -1]) + '/OutputFolder'

    print('temp_output_dir', temp_output_dir)
    try:
        os.mkdir(temp_output_dir)   
    except Exception as ex:
        ...
    output_dir = os.path.join(temp_output_dir, os.path.basename(pdf_path).upper().replace('.PDF', '')) + 'Images'
    print('output_dir', output_dir)
    try:
        os.mkdir(output_dir)    
    except Exception as ex:
        print('exception ', ex)
    _pages =  convert_from_path(pdf_path, dpi=300)
    image_paths = []    
    for i, _page in enumerate(_pages):
        img_path = os.path.join(output_dir, 'page_%d.jpg' % (i + 1))
        _page.save(img_path, 'JPEG')
        image_paths.append(img_path)

    
# for test_file in os.listdir('/home/nikhilmanvesh/AIDoctor/TestFiles/'):
#     pdf_to_image_conversion('/home/nikhilmanvesh/AIDoctor/TestFiles/%s' % test_file)

_image_path = '/home/nikhilmanvesh/AIDoctor/OutputFolder/232717Images/page_3.jpg'
_result = extract_text_from_images(image_path=_image_path, 
                                   model_name='cognitivecomputations')
print(_result)
