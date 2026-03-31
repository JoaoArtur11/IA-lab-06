"""
tarefa2_bpe_training.py
=======================
Tarefa 2 do Laboratorio de NLP — Merge de Pares e Loop de Treinamento BPE.

Responsabilidade deste modulo:
  - Definir merge_vocab(par, vocab): funde um par de simbolos no vocabulario
  - Definir treinar_bpe(vocab, K): loop principal de treinamento BPE
  - Executar as 5 iteracoes e exibir o progresso quando rodado diretamente

Depende de:
  tarefa1_get_stats.py  (importa get_stats e VOCAB_INICIAL)

Uso standalone:
  python tarefa2_bpe_training.py
"""

# Importa get_stats e o vocabulario padrao definidos na Tarefa 1
from tarefa1_get_stats import get_stats, VOCAB_INICIAL


def merge_vocab(par: tuple, vocab_entrada: dict) -> dict:
    """
    Funde um par de simbolos adjacentes em todo o vocabulario.

    Substitui todas as ocorrencias da sequencia 'simbolo_a simbolo_b'
    (separados por espaco) pelo token unificado 'simbolo_asimbolo_b'
    em cada entrada do vocabulario.

    Parametros:
        par (tuple): Tupla com os dois simbolos a fundir.
                     Ex: ('e', 's') -> funde em 'es'
        vocab_entrada (dict): Vocabulario atual com palavras segmentadas.

    Retorna:
        dict: Novo vocabulario com o merge aplicado em todas as entradas.

    Exemplo:
        >>> merge_vocab(('e', 's'), {'n e w e s t </w>': 6})
        {'n e w es t </w>': 6}
    """
    vocab_saida = {}

    # Monta a string de busca (par separado por espaco) e o novo token
    # Ex: ('e', 's') -> par_str = 'e s', novo_token = 'es'
    par_str    = ' '.join(par)  # 'e s'
    novo_token = ''.join(par)   # 'es'

    for palavra, frequencia in vocab_entrada.items():
        # Substitui todas as ocorrencias do par pelo token fundido
        nova_palavra = palavra.replace(par_str, novo_token)
        vocab_saida[nova_palavra] = frequencia

    return vocab_saida


def treinar_bpe(vocab_inicial: dict, num_iteracoes: int) -> dict:
    """
    Executa o loop principal do algoritmo BPE por K iteracoes.

    Algoritmo (Sennrich et al., 2016):
      Inicializa com caracteres individuais separados por espaco.
      Repete K vezes:
        1. Calcula frequencia de todos os pares adjacentes (get_stats).
        2. Seleciona o par de maior frequencia.
        3. Funde esse par em um novo simbolo (merge_vocab).
        4. Imprime o progresso da iteracao.

    Parametros:
        vocab_inicial (dict): Vocabulario de partida (simbolos separados).
        num_iteracoes (int): Numero K de merges a executar.

    Retorna:
        dict: Vocabulario final apos todos os merges aplicados.
    """
    vocab = vocab_inicial.copy()

    for iteracao in range(1, num_iteracoes + 1):
        print(f"\n{'='*50}")
        print(f"Iteracao {iteracao}:")

        # Passo 1 - Calcula todos os pares e suas frequencias
        pares = get_stats(vocab)

        if not pares:
            print("  Nenhum par encontrado. Encerrando treinamento.")
            break

        # Passo 2 - Seleciona o par de maior frequencia
        # Em caso de empate, max() retorna o primeiro encontrado na iteracao do dict
        par_mais_frequente = max(pares, key=lambda p: pares[p])
        print(f"  Par mais frequente: {par_mais_frequente}  "
              f"(frequencia: {pares[par_mais_frequente]})")

        # Passo 3 - Aplica o merge em todo o vocabulario
        vocab = merge_vocab(par_mais_frequente, vocab)

        # Passo 4 - Exibe o vocabulario atualizado
        print("  Novo vocab:")
        for palavra, freq in vocab.items():
            print(f"    '{palavra}': {freq}")

    print(f"\n{'='*50}")
    return vocab


def executar_tarefa2() -> dict:
    """
    Executa e imprime os resultados da Tarefa 2.

    Roda o treinamento BPE com K=5 iteracoes sobre o vocabulario inicial
    da Tarefa 1, exibe o vocabulario final e os tokens aprendidos.

    Retorna:
        dict: Vocabulario final apos o treinamento BPE.
    """
    linha = "=" * 54

    print(f"\n{linha}")
    print("  TAREFA 2 - Treinamento BPE (K = 5 iteracoes)")
    print(f"{linha}")

    K = 5
    vocab_final = treinar_bpe(VOCAB_INICIAL, num_iteracoes=K)

    # Exibe resumo do vocabulario final
    print("\nVocabulario final apos treinamento BPE:")
    for palavra, freq in vocab_final.items():
        print(f"  '{palavra}': {freq}")

    # Coleta e exibe todos os tokens (subpalavras) distintos aprendidos
    tokens_aprendidos = set()
    for palavra in vocab_final:
        tokens_aprendidos.update(palavra.split())

    print("\nTokens (subpalavras) aprendidos pelo BPE:")
    for token in sorted(tokens_aprendidos):
        print(f"  '{token}'")

    # Verifica formacao do token esperado 'est</w>'
    if 'est</w>' in tokens_aprendidos:
        print("\n[OK] Token 'est</w>' formado com sucesso!")

    return vocab_final


# Permite rodar este modulo diretamente para testar apenas a Tarefa 2
if __name__ == "__main__":
    executar_tarefa2()
