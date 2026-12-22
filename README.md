# Project Description

This project is a 3-part Gated RAG system meant for answering biomedical-related queries. Running `python rag_app.py` **after setup** will start a CLI where your questions can be submitted.

Setup involves running all three of:

`docker compose up -d --wait`

`ollama serve`

`.\kev\.venv\Scripts\python.exe -m kev.serve --run runs\kev-0.8b-medhallu --port 8009`

after installation.

**Note:** You will need to separately uninstall torch and reinstall it using the command

`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`

(also found in requirements.txt) if you want to use your gpu. 

# Installation

This codebase has 3 major external dependencies: Docker, Kev, and Ollama (Also PubMedQA and MedHallu, but those come with)

## Docker

I used a docker image called pgvector/pgvector:pg18-bookworm which comes with postgres and the pgvector extension installed, which is useful as a vector database to store embeddings with an HNSW index for quick semantic retrieval.

Docker can be installed on Windows from https://www.docker.com/products/docker-desktop/, and does generally depend on WSL2 to run linux VMs (which should just be a quick `wsl --install` in PowerShell if you don't have it)

You don't need to make a Docker account, and can follow the installation instructions until you see "Docker engine is running" in the bottom left corner of the ui. Everything else using Docker will be handled by the docker-compose YAML file in the repo.

## Kev

Kev contains the original Kev model (really a LoRA trained on Qwen) in a separate repo with fine-tuning and server scripts for ease of use.

Simply clone https://github.com/jaredpalmer/kev **into the base project directory** (should be 744-final-project/kev/, when this README file is 744-final-project/README.md)

Setup the repo's virtual environment by navigating into the directory with `cd kev` and running `uv sync --extra serve`. uv is a Python package manager among other things, if you don't have it installed yet you can find it here: https://docs.astral.sh/uv/getting-started/installation/ 

It's quite lightweight and useful!

## Ollama and Llama3.1:8b

Ollama is a useful tool for running local LLMs, they have a custom kernel which keeps performance high while running quickly and allowing you to quantize the models to save on memory. You can download here: https://ollama.com/

I used Llama3.1:8b and while in principle you can use any LLM in place, you would have to adjust the default model variables throughout the code in order to do so. Everything in this codebase should default to running on cpu if you do not have a sufficient gpu, so as long as you have ~8GB of RAM free the models I used should both be able to fit.

To download the model, make sure Ollama has been installed, open up a new terminal so that the program is in your path environment, and execute `ollama run llama3.1:8b` Type /bye or close the terminal to leave, and if you don't restart your computer after executing this command, you should be able to skip any `ollama serve` commands here.

# Setup

## Database

With the dependencies installed we can perform the setup. First, create a virtual environment (this project used python 3.14.3), and then use `pip install -r requirements.txt` to download the required packages.

Setup the database using docker by simply running `docker compose up -d --wait` within the project environment. 

This will download the docker image and run the initialization script in db/ to create the vector database. A different port (5434) was used than the default postgres port (5432) because I have a separate installation of postgres running on my computer and you might too. if there are strange errors it may be worth checking whether the port is already listening, and you can change it to an empty one (make sure to change the url in db.py as well if you do so).

The database secrets are stored in the .env file, which is uploaded to github for ease of use. Obviously if this were intended to be used as a real application, real username and passwords should be set up after repo cloning and not made public.

## Kev Service

Kev is run on its own service (local), with API calls made to get responses. The service must be running when evaluating Kev, such as in kev_llama_eval.py. To start it, use `.\kev\.venv\Scripts\python.exe -m kev.serve --run runs\kev-0.8b-medhallu --port 8009`

You can add the `--device cuda` tag to the command in order to load Kev onto your GPU, however, as long as the calls are kept to a small number, cpu is good enough usually and saves your VRAM for Llama3.1.

This runs *my* finetuned version, stored in my runs directory.

You can use `.\kev\.venv\Scripts\python.exe -m kev.serve --run jaredpalmer/kev-0.8b --port 8009` for the default.

# Run

`eval_medhallu.py` (which uses the fine-tuned version of kev) relies on kev's own evaluation scripts so I didn't set up an example database (it wouldn't make much sense to fine tune on 5 examples anyways). if you want to run it, it expects gpu, and you need to use kev's venv either by activating it normally or directly referencing the python executable:

`.\kev\.venv\Scripts\python.exe eval_medhallu.py`

Other than that, each script can parse a --limit tag with a small number of examples, initially for testing but can be used by you to keep evals short and test the code.

I would recommend running

`python eval_pmqa.py --limit 10`

`python eval_retrieval.py --limit 10`

`python kev_llama_eval.py --limit 10`

especially if you are on cpu, as it can take upwards of 5 minutes for llama to generate a complete response on my laptop (you can choose an even smaller number if it takes too long). Note that `kev_llama_eval` can only evaluate as many outputs as generated by `eval_pmqa`.

You can embed abstracts from PubMed sourced from pubmed_data with the `embed_pipeline.py` file, again with the --limit tag

`python embed_pipeline --limit 10`

`python rag_app.py` starts the full system, and relies on the database, ollama, and kev services to all be up. It is a simple CLI that lets you ask questions and returns Llama's response or just the retrieved documents if Kev detects a hallucination. Use one of the first questions like "Does fGF10 promote regional foetal cardiomyocyte proliferation and adult cardiomyocyte cell-cycle re-entry?" after running the short eval_retrieval to ensure the relevant contexts are in the database if you want to pass the hallucination gate.

Remember to run

`docker compose up -d --wait`

`ollama serve`

`.\kev\.venv\Scripts\python.exe -m kev.serve --run runs\kev-0.8b-medhallu --port 8009`

from the project directory to start all of these services *before* running `rag_app.py`.

Type "quit" or press Enter with an empty query to quit.

