<h1 align="center"> Natural Language Processing  with Hugging Face Transformers </h1>
<p align="center"> Generative AI Guided Project on Cognitive Class by IBM</p>

<div align="center">

<img src="https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54">
<img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white">

</div>

## Name : Muhammad Sirojul Fuad

## My todo : 

### 1. Example 1 - Sentiment Analysis

```
# TODO :
classifier = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
classifier("In this economy , everything is difficult")
```

Result : 

```
[{'label': 'NEGATIVE', 'score': 0.995189905166626}]
```

Analysis on example 1 : 

Model berhasil mengenali kalimat "In this economy, everything is difficult" sebagai bersentimen negatif dengan keyakinan sangat tinggi, sekitar 99,5%. Ini menunjukkan model peka terhadap kata bermakna negatif seperti "difficult", sehingga bisa dipakai untuk menilai opini atau ulasan.


### 2. Example 2 - Topic Classification

```
# TODO :
classifier = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
classifier(
    "Rising inflation and high interest rates have made it harder for households to afford daily needs, while small businesses struggle to keep their operations running amid weakening consumer demand.",
    candidate_labels=["economy", "technology", "sports"],
)
```

Result : 

```
{'sequence': 'Rising inflation and high interest rates have made it harder for households to afford daily needs, while small businesses struggle to keep their operations running amid weakening consumer demand.',
 'labels': ['economy', 'sports', 'technology'],
 'scores': [0.9310880899429321, 0.04133877158164978, 0.027573149651288986]}
```

Analysis on example 2 : 

Model memilih label "economy" dengan skor sekitar 93%, jauh di atas "sports" dan "technology". Jadi terlihat model mampu mencocokkan isi paragraf dengan topik yang paling relevan hanya dari pemahaman bahasanya secara umum.

### 3. Example 3 and 3.5 - Text Generator

```
# TODO :
generator = pipeline("text-generation", model="distilgpt2") # or change to gpt-2
generator(
    "In this economy, saving money has become",
    max_length=30, # you can change this
    num_return_sequences=2, # and this too
)
```

Result : 

```
[{'generated_text': 'In this economy, saving money has become a major driver of the economy, which has grown by 7.6 percent in the last five years. It also has increased by 6.5 percent over the same period. The growth rate was 4.9 percent in 2016, a 2.2 percent increase in 2016, and a 1.2 percent increase in 2017.\n\n\n\n\n ... (trailing newline padding) ... \n\n\n\n\n'},
 {'generated_text': 'In this economy, saving money has become a central part of our economy, providing an important financial incentive for many of us to pursue good business.\n\n\nThat is why, in 2016, the US economy expanded by about 1.5%, or nearly $7 trillion, to $21.5 billion, and the US GDP grew only 0.5% in 2016.\nThat is the full story of the American economy, as it is, that the US economy has grown by about 1.5% since the end of the Great Recession, and is continuing to grow.\nThe US economy began to expand by about 1.5%, or nearly $7 trillion, which means that it continues to grow and grow by about 1.5% for the first time since the Great Recession.\nIn the year that ended July 2016, the US economy expanded by about 2.1%, or roughly $6 trillion, through the first quarter of 2016, and by about 1.1%, respectively.\nThe US economy has grown by about 1.5%, or nearly $6 trillion, since the end of the Great Recession.\nThat is why, in 2016, the US economy expanded by about 1.5%, or nearly $6 trillion, which means that it continues to grow and grow by about 1.5'}]
```

Analysis on example 3 : 

Model melanjutkan kalimat "In this economy, saving money has become" menjadi dua paragraf tentang ekonomi yang cukup lancar dibaca. Tata bahasanya rapi, tetapi angka dan faktanya terlihat mengada-ada karena modelnya kecil.

```
unmasker = pipeline("fill-mask", "distilroberta-base")
unmasker("The price of basic goods keeps <mask> every month", top_k=4)
```

Result : 

```
[{'score': 0.6146973967552185,
  'token': 2227,
  'token_str': ' rising',
  'sequence': 'The price of basic goods keeps rising every month'},
 {'score': 0.09916844218969345,
  'token': 10907,
  'token_str': ' climbing',
  'sequence': 'The price of basic goods keeps climbing every month'},
 {'score': 0.09635946154594421,
  'token': 2284,
  'token_str': ' increasing',
  'sequence': 'The price of basic goods keeps increasing every month'},
 {'score': 0.06449887901544571,
  'token': 6614,
  'token_str': ' dropping',
  'sequence': 'The price of basic goods keeps dropping every month'}]
```

Analysis on example 3.5 : 

Model menebak kata yang ditutup pada kalimat "The price of basic goods keeps `<mask>` every month" dengan baik. Tebakan teratas "rising" sekitar 61% sangat pas dengan konteks inflasi, dan pilihan lain seperti "climbing" dan "increasing" pun bermakna mirip. Ini menunjukkan model paham tata bahasa dan makna kalimat.

### 4. Example 4 - Name Entity Recognition (NER)

```
ner = pipeline("ner", model="dbmdz/bert-large-cased-finetuned-conll03-english", aggregation_strategy="simple")
ner("Purbaya, the Minister of Finance of Indonesia, gave a speech about the national economy at Bank Indonesia in Jakarta")
```

Result : 

```
[{'entity_group': 'PER',
  'score': np.float32(0.99264765),
  'word': 'Purbaya',
  'start': 0,
  'end': 7},
 {'entity_group': 'ORG',
  'score': np.float32(0.79798675),
  'word': 'Finance',
  'start': 25,
  'end': 32},
 {'entity_group': 'LOC',
  'score': np.float32(0.9825904),
  'word': 'Indonesia',
  'start': 36,
  'end': 45},
 {'entity_group': 'ORG',
  'score': np.float32(0.9955982),
  'word': 'Bank Indonesia',
  'start': 91,
  'end': 105},
 {'entity_group': 'LOC',
  'score': np.float32(0.9982388),
  'word': 'Jakarta',
  'start': 109,
  'end': 116}]
```

Analysis on example 4 : 

Model berhasil mengenali nama orang ("Purbaya"), organisasi ("Bank Indonesia"), dan lokasi ("Indonesia", "Jakarta") dengan keyakinan kebanyakan di atas 98%. Kelemahannya hanya pada kata "Finance" yang dianggap organisasi dengan skor sekitar 80%, menandakan kata jabatan yang ambigu masih agak sulit bagi model.

### 5. Example 5 - Question Answering

```
qa_model = pipeline("question-answering", model="distilbert-base-cased-distilled-squad")
question = "What is the main cause of rising prices in this economy?"
context = "In this economy, everything is difficult because high inflation has caused the prices of food, fuel, and housing to rise sharply over the past year."
qa_model(question = question, context = context)
```

Result : 

```
{'score': 0.9783534407615662, 'start': 49, 'end': 63, 'answer': 'high inflation'}
```

Analysis on example 5 : 

Model menjawab "high inflation" dengan keyakinan sangat tinggi, sekitar 98%. Jawaban itu diambil langsung dari potongan teks konteks, bukan dikarang sendiri. Ini menunjukkan model kuat dalam memahami bacaan dan mengambil informasi yang tepat dari sebuah paragraf.

### 6. Example 6 - Text Summarization

```
# TODO :
# The Summarizer class was defined in Example 6 above; we just re-instantiate it here.
summarizer = Summarizer("sshleifer/distilbart-cnn-12-6")

summarizer(
    """
Kondisi ekonomi global saat ini sedang menghadapi banyak tantangan. Inflasi yang tinggi telah menyebabkan harga kebutuhan pokok seperti makanan, bahan bakar, dan perumahan naik secara signifikan. Banyak rumah tangga kesulitan memenuhi kebutuhan sehari-hari, sementara usaha kecil dan menengah berjuang untuk tetap bertahan akibat melemahnya daya beli masyarakat. Bank sentral di berbagai negara telah menaikkan suku bunga untuk menekan laju inflasi, namun langkah ini juga memperlambat pertumbuhan ekonomi dan meningkatkan risiko resesi. Dalam situasi seperti ini, banyak orang mulai mengurangi pengeluaran, menunda pembelian besar, dan mencari cara untuk menabung lebih banyak. Pemerintah juga berupaya memberikan bantuan sosial dan kebijakan stimulus untuk membantu masyarakat yang paling terdampak oleh tekanan ekonomi ini.
"""
)
```

> Note : in this newer version of `transformers`, `pipeline()` no longer supports the `"summarization"` task, so a small `Summarizer` wrapper class (built on `AutoModelForSeq2SeqLM`) is defined in Example 6 and reused here.

Result : 

```
[{'summary_text': ' Kondisi ekonomi global sedang menghadapi banyak tantangan . Inflasi yang tinggi telah menyebabkan harga kebutuhan pokok seperti makanan, bahan bakar, dan perumahan naik secara signifikan .'}]
```

Analysis on example 6 :

Model meringkas paragraf panjang berbahasa Indonesia tentang ekonomi global menjadi dua kalimat singkat yang tetap memuat inti pesannya yakni ekonomi sedang banyak tantangan dan harga kebutuhan pokok naik. Walaupun model ini dilatih dengan berita berbahasa Inggris, hasil ringkasannya tetap bisa dibaca dengan baik dalam bahasa Indonesia.

### 7. Example 7 - Translation

```
translator_id = Translator("Helsinki-NLP/opus-mt-id-fr")
translator_id("Di ekonomi seperti ini, semua orang harus pintar mengatur uang")
```

> Note : in this newer version of `transformers`, the plain `"translation"` task was also removed from `pipeline()`, so a `Translator` wrapper class (built on `AutoModelForSeq2SeqLM`) is defined in Example 7 and reused here.

Result : 

```
[{'translation_text': "Dans une économie comme celle-ci, tout le monde doit être bon pour gérer l'argent."}]
```

Analysis on example 7 :

Model menerjemahkan kalimat "Di ekonomi seperti ini, semua orang harus pintar mengatur uang" ke bahasa Prancis dengan alami dan tata bahasa yang benar. Maknanya tetap terjaga, misalnya "pintar mengatur uang" diterjemahkan menjadi "bon pour gérer l'argent". Ini menunjukkan model Helsinki-NLP cukup andal untuk terjemahan langsung Indonesia ke Prancis.

---

## Analysis on this project

Proyek ini memperkenalkan secara praktis berbagai tugas inti dalam Natural Language Processing (NLP) menggunakan Hugging Face Transformers. Tugas-tugas yang dicakup meliputi analisis sentimen, klasifikasi topik tanpa pelatihan khusus (zero-shot), pembangkitan teks, pemodelan kata bertopeng (masked language modeling), pengenalan entitas bernama, tanya jawab, peringkasan, dan penerjemahan mesin.
Dengan menggunakan tema yang konsisten pada setiap contoh, seperti ekonomi, bisa dilihat dengan jelas bagaimana setiap tugas memandang teks yang sama dari sudut yang berbeda. Pelajaran utama dari proyek ini adalah betapa sedikitnya kode yang dibutuhkan untuk menjalankan model pra-latih. Selain itu, ada pelajaran penting lain yang bersifat teknis versi pustaka sangat berpengaruh pada ouput yang dihasilkan. 
