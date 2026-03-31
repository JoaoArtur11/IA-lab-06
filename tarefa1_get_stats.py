"""
tarefa1_get_stats.py
====================
Tarefa 1 do Laboratorio de NLP — Funcao de Frequencia de Pares (get_stats).

Responsabilidade deste modulo:
  - Definir a funcao get_stats(vocab)
  - Executar a validacao obrigatoria quando rodado diretamente

Uso standalone:
  python tarefa1_get_stats.py
"""

# Vocabulario inicial obrigatorio conforme enunciado do laboratorio
VOCAB_INICIAL = {
    'l o w </w>':       5,
    'l o w e r </w>':   2,
    'n e w e s t </w>': 6,
    'w i d e s t </w>': 3,
}


def get_stats(vocab: dict) -> dict:
    """
    Calcula a frequencia de todos os pares de simbolos adjacentes no vocabulario.

    Para cada entrada do vocabulario (ex: 'l o w </w>' com frequencia 5),
    separa os simbolos por espaco e conta quantas vezes cada par adjacente
    aparece, ponderado pela frequencia da palavra no corpus.

    Parametros:
        vocab (dict): Chaves sao palavras segmentadas (simbolos separados
                      por espaco); valores sao as frequencias no corpus.
                      Ex: {'l o w </w>': 5, 'n e w e s t </w>': 6}

    Retorna:
        dict: Chaves sao tuplas (simbolo_a, simbolo_b); valores sao as
              frequencias acumuladas do par em todo o vocabulario.
              Ex: {('e', 's'): 9, ('s', 't'): 9, ...}
    """
    pares = {}

    for palavra, frequencia in vocab.items():
        # Separa a palavra em lista de simbolos individuais
        # Ex: 'n e w e s t </w>' -> ['n','e','w','e','s','t','</w>']
        simbolos = palavra.split()

        # Janela deslizante de tamanho 2: percorre todos os pares adjacentes
        for i in range(len(simbolos) - 1):
            par = (simbolos[i], simbolos[i + 1])

            # Acumula a frequencia ponderada pela frequencia da palavra
            if par in pares:
                pares[par] += frequencia
            else:
                pares[par] = frequencia

    return pares


def executar_tarefa1() -> dict:
    """
    Executa e imprime os resultados da Tarefa 1.

    Exibe o vocabulario inicial, todos os pares calculados e
    realiza a validacao obrigatoria do par ('e', 's') == 9.

    Retorna:
        dict: Dicionario de pares calculado por get_stats.
    """
    linha = "=" * 54

    print(f"\n{linha}")
    print("  TAREFA 1 - get_stats: Frequencia de Pares Adjacentes")
    print(f"{linha}")

    # Exibe vocabulario de entrada
    print("\nVocabulario inicial:")
    for palavra, freq in VOCAB_INICIAL.items():
        print(f"  '{palavra}': {freq}")

    # Calcula os pares
    pares = get_stats(VOCAB_INICIAL)

    # Exibe resultado ordenado por frequencia decrescente
    print("\nPares adjacentes e suas frequencias (decrescente):")
    for par, freq in sorted(pares.items(), key=lambda x: -x[1]):
        print(f"  {par}: {freq}")

    # Validacao obrigatoria: ('e', 's') deve ter valor 9
    # 6 ocorrencias em 'n e w e s t </w>' + 3 em 'w i d e s t </w>' = 9
    valor_es = pares[('e', 's')]
    assert valor_es == 9, f"ERRO: par ('e','s') deveria ser 9, mas e {valor_es}"
    print(f"\n[OK] Validacao: par ('e', 's') = {valor_es}")
    print("     Calculo: 6x em 'newest' + 3x em 'widest' = 9")

    return pares


# Permite rodar este modulo diretamente para testar apenas a Tarefa 1
if __name__ == "__main__":
    executar_tarefa1()
