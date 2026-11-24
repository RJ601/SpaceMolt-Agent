# Setup 
cd SpaceMolt_MAS_Starter
py -3.11 -m venv .venv
source .venv/Scripts/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -m scripts.verify_local

Visit https://spacemolt.com/dashboard and obtain a registration code

# Register (Registration Code Required)
python examples/pilot_setup.py register --username [] --empire []
python examples/pilot_setup.py register --username [] --empire []

# Tool Registry
python tools.py --role miner --compact