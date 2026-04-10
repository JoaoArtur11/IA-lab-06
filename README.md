# Tokenizacao com BPE e WordPiece
## Laboratorio de NLP — Implementacao do Zero

---

## Sumario

1. [O que e BPE (Byte Pair Encoding)](#o-que-e-bpe)
2. [O que e WordPiece](#o-que-e-wordpiece)
3. [O que significa `##` nos tokens](#o-que-significa--nos-tokens)
4. [Por que subpalavras evitam vocabulario desconhecido](#por-que-subpalavras-evitam-vocabulario-desconhecido)
5. [Estrutura do projeto](#estrutura-do-projeto)
6. [Como rodar o codigo](#como-rodar-o-codigo)
7. [Saida esperada](#saida-esperada)

---

## O que e BPE

**Byte Pair Encoding (BPE)** e um algoritmo de compressao de dados adaptado para NLP pela equipe do paper *"Neural Machine Translation of Rare Words with Subword Units"* (Sennrich et al., 2016).

### Intuicao

Imagine que voce precisa criar um vocabulario para um modelo de linguagem. Se voce usar palavras inteiras, vai encontrar dois problemas:

- **Vocabulario enorme:** milhoes de palavras diferentes em qualquer corpus real.
- **Palavras desconhecidas ([UNK]):** palavras novas ou raras que nao estao no vocabulario.

O BPE resolve isso aprendendo **subpalavras**: fragmentos menores que palavras, mas maiores que caracteres individuais.

### Como funciona

```
Entrada: corpus de texto

1. Inicializa o vocabulario com caracteres individuais
   Ex: 'n e w e s t </w>'  (</w> marca fim de palavra)

2. Repete K vezes:
   a. Conta todos os pares de simbolos adjacentes
   b. Seleciona o par mais frequente
   c. Funde esse par em um novo simbolo

3. Resultado: vocabulario de subpalavras aprendidas
```

### Exemplo passo a passo (K=5)

```
Vocabulario inicial:
  'l o w </w>'       : 5
  'l o w e r </w>'   : 2
  'n e w e s t </w>' : 6
  'w i d e s t </w>' : 3

Iteracao 1 — par mais frequente: ('e', 's') = 9
  'n e w es t </w>' : 6
  'w i d es t </w>' : 3

Iteracao 2 — par mais frequente: ('es', 't') = 9
  'n e w est </w>' : 6
  'w i d est </w>' : 3

Iteracao 3 — par mais frequente: ('est', '</w>') = 9
  'n e w est</w>' : 6   <-- token "est</w>" formado!
  'w i d est</w>' : 3

Iteracao 4 — par mais frequente: ('l', 'o') = 7
  'lo w </w>'     : 5
  'lo w e r </w>' : 2

Iteracao 5 — par mais frequente: ('lo', 'w') = 7
  'low </w>'     : 5    <-- token "low" formado!
  'low e r </w>' : 2
```

O BPE naturalmente aprende tokens como `est</w>`, `low`, `er` — subpalavras morfologicamente significativas.

---

## O que e WordPiece

**WordPiece** e um algoritmo de tokenizacao por subpalavras usado pelo BERT e outros modelos do Google. Foi descrito no paper *"Japanese and Korean Voice Search"* (Schuster & Nakamura, 2012) e popularizado com o BERT.

### Diferenca entre BPE e WordPiece

| Caracteristica        | BPE                              | WordPiece                             |
|-----------------------|----------------------------------|---------------------------------------|
| **Criterio de merge** | Frequencia absoluta do par       | Maximize a probabilidade do corpus    |
| **Direcao**           | Bottom-up (char -> subpalavra)   | Bottom-up (char -> subpalavra)        |
| **Marcacao**          | `</w>` no fim de palavra         | `##` no inicio de continuacoes        |
| **Uso principal**     | GPT, RoBERTa, modelos generativos| BERT, DistilBERT, modelos de encoder  |

### Como o WordPiece tokeniza

O tokenizador do BERT usa um vocabulario pre-treinado com ~120.000 subpalavras para 104 idiomas (no modelo multilingual). Ao tokenizar uma nova palavra:

```
1. Tenta encontrar a palavra inteira no vocabulario.
2. Se nao encontrar, divide da esquerda para direita,
   buscando o prefixo mais longo disponivel.
3. O restante recebe o prefixo ## e repete o processo.
```

Exemplo com `"transformer"`:

```
transform   -> encontrado no vocabulario
##er        -> continuacao, encontrado com ##
```

Exemplo com `"inconstitucionalmente"`:

```
in          -> prefixo mais longo encontrado
##con       -> continuacao
##stitu     -> continuacao
##cion      -> continuacao
##almente   -> sufixo final
```

---

## O que significa `##` nos tokens

O prefixo `##` e a convencao do WordPiece para indicar que um token e uma **continuacao** (sufixo) da palavra anterior — ele **nao** comeca uma nova palavra.

### Visualizacao

```
Texto: "transformer"

Tokens: ['transform', '##er']
         ^^^^^^^^^   ^^^^
         inicio      continuacao (mesmo palavra)


Texto: "hiper-parametros"

Tokens: ['hi', '##per', '-', 'par', '##am', '##etro', '##s']
         ^^    ^^^^^    ^    ^^^    ^^^^^   ^^^^^^    ^^
         ini   cont    sep  ini    cont    cont      cont
```

### Regra simples

- Token **sem** `##` = inicio de uma nova palavra (ou palavra completa).
- Token **com** `##` = continuacao da palavra anterior, deve ser concatenado sem espaco.

Para reconstruir o texto original a partir dos tokens:

```python
tokens = ['transform', '##er', 'is', 'great']
texto  = ''

for token in tokens:
    if token.startswith('##'):
        texto += token[2:]   # remove ## e concatena sem espaco
    else:
        texto += ' ' + token # nova palavra com espaco

print(texto.strip())  # "transformer is great"
```

---

## Por que subpalavras evitam vocabulario desconhecido

Em modelos baseados em **palavras inteiras**, qualquer palavra que nao esteja no vocabulario fixo e substituida por `[UNK]` (Unknown). Isso causa varios problemas:

```
Vocabulario: {casa, carro, bolo, ...}

Entrada: "tokenizacao"
Saida:   [UNK]         <- toda informacao perdida!
```

Com **subpalavras** (BPE ou WordPiece), a mesma palavra e decomposta em fragmentos conhecidos:

```
Entrada: "tokenizacao"
Saida:   ['token', '##iza', '##cao']  <- informacao preservada!
```

### Vantagens concretas

**1. Cobertura total do vocabulario**
Qualquer sequencia de caracteres pode ser representada, mesmo no pior caso usando caracteres individuais. O token `[UNK]` praticamente nunca aparece.

**2. Generalizacao morfologica**
O modelo aprende que `##mente`, `##cao`, `##ismo` sao sufixos com significado. Ao encontrar `"rapidamente"`, mesmo que nunca tenha visto essa palavra exata, ele reconhece `rapida` + `##mente`.

**3. Compartilhamento de parametros entre formas flexionadas**
`corr`, `##er`, `##endo`, `##eu` podem ser reutilizados para `correr`, `correndo`, `correu` sem precisar de uma entrada separada para cada forma.

**4. Vocabulario compacto e multilingual**
O `bert-base-multilingual-cased` usa ~120.000 subpalavras para cobrir 104 idiomas — algo impossivel com vocabularios de palavras inteiras.

**5. Robustez a erros tipograficos**
`"transofrmer"` (erro de digitacao) ainda vai ser tokenizado em partes reconheciveis, enquanto seria `[UNK]` num modelo de palavras inteiras.

---

## Estrutura do projeto

```
laboratorio-nlp/
|
|-- bpe_tokenizer.py     # Codigo principal completo
|-- README.md            # Este arquivo
```

### Funcoes implementadas em `bpe_tokenizer.py`

| Funcao               | Descricao                                              |
|----------------------|--------------------------------------------------------|
| `get_stats(vocab)`   | Conta frequencia de pares adjacentes no vocabulario    |
| `merge_vocab(par, v)`| Funde um par de simbolos em todo o vocabulario         |
| `treinar_bpe(v, K)`  | Loop principal de treinamento BPE por K iteracoes      |
| `tokenizar_wordpiece(texto)` | Tokeniza texto com BERT Multilingual (HF)    |
| `main()`             | Executa e valida todas as 3 tarefas                    |

---

## Como rodar o codigo

### Pre-requisitos

- Python 3.8 ou superior
- Conexao com internet (para download do modelo BERT na Tarefa 3)

### Instalacao das dependencias

```bash
pip install transformers
```

### Execucao

```bash
python bpe_tokenizer.py
```

### Execucao da Tarefa 3 isoladamente (apenas WordPiece)

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

texto = "Os hiper-parametros do transformer sao inconstitucionalmente dificeis de ajustar."
tokens = tokenizer.tokenize(texto)

print(tokens)
```

### Saida esperada da Tarefa 3

```python
['Os', 'hi', '##per', '-', 'par', '##am', '##etro', '##s', 'do',
 'transform', '##er', 'sao', 'in', '##con', '##stitu', '##cion',
 '##almente', 'difi', '##ceis', 'de', 'ajust', '##ar', '.']
```

---

## Saida esperada

### Tarefa 1 — get_stats

```
Pares adjacentes e suas frequencias (decrescente):
  ('e', 's'): 9      <- validacao obrigatoria
  ('s', 't'): 9
  ('t', '</w>'): 9
  ('w', 'e'): 8
  ('l', 'o'): 7
  ...

[OK] Validacao: par ('e', 's') = 9
```

### Tarefa 2 — Treinamento BPE (K=5)

```
Iteracao 1:
  Par mais frequente: ('e', 's')  (frequencia: 9)
  Novo vocab:
    'l o w </w>': 5
    'l o w e r </w>': 2
    'n e w es t </w>': 6
    'w i d es t </w>': 3

Iteracao 2:
  Par mais frequente: ('es', 't')  (frequencia: 9)
  Novo vocab:
    ...
    'n e w est </w>': 6
    'w i d est </w>': 3

Iteracao 3:
  Par mais frequente: ('est', '</w>')  (frequencia: 9)
  Novo vocab:
    ...
    'n e w est</w>': 6    <- token est</w> formado!
    'w i d est</w>': 3

[OK] Token 'est</w>' formado com sucesso!
```

### Tarefa 3 — WordPiece

```
Tokens WordPiece (23 tokens):
  ['Os', 'hi', '##per', '-', 'par', '##am', '##etro', '##s',
   'do', 'transform', '##er', 'sao', 'in', '##con', '##stitu',
   '##cion', '##almente', 'difi', '##ceis', 'de', 'ajust', '##ar', '.']
```

---

## Referencias

- Sennrich, R., Haddow, B., & Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units*. ACL 2016.
- Devlin, J., Chang, M. W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019.
- Schuster, M., & Nakamura, K. (2012). *Japanese and Korean Voice Search*. ICASSP 2012.
- [Hugging Face Tokenizers Documentation](https://huggingface.co/docs/transformers/main_classes/tokenizer)

*O uso de IA foi feito para auxiliar no entendimento do laboratório e na geração de textos complementares.

