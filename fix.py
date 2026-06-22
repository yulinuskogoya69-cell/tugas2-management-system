import json

file_path = r'd:\bike_rental_analysis.ipynb\mis-bi-bike-rental-mahasiswa\notebook\bike_rental_analysis.ipynb'
with open(file_path, 'r', encoding='utf-8') as f:
    d = json.load(f)

new_source = [
    "import os\n",
    "import pandas as pd\n",
    "\n",
    "# Cek apakah file day.csv ada. Jika tidak, minta user untuk upload secara interaktif.\n",
    "file_path = 'day.csv'\n",
    "if not os.path.exists(file_path):\n",
    "    try:\n",
    "        from google.colab import files\n",
    "        print('File tidak ditemukan. Silakan klik tombol Choose Files di bawah untuk mengunggah dataset Anda:')\n",
    "        uploaded = files.upload()\n",
    "        file_path = list(uploaded.keys())[0]\n",
    "    except ImportError:\n",
    "        print('Pastikan file dataset ada di folder yang sama dengan notebook ini.')\n",
    "\n",
    "df = pd.read_csv(file_path)\n",
    "df.head()"
]

d['cells'][4]['source'] = new_source

with open(file_path, 'w', encoding='utf-8') as f:
    json.dump(d, f, indent=1)

print("Notebook updated.")
