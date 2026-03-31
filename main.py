"""
main.py
=======
Ponto de entrada do Laboratorio de NLP — Tokenizacao com BPE e WordPiece.

Este arquivo orquestra a execucao das tres tarefas do laboratorio em sequencia,
importando cada modulo especializado e chamando sua funcao de execucao.

Estrutura do projeto:
  main.py                  <- voce esta aqui
  tarefa1_get_stats.py     <- Tarefa 1: funcao get_stats
  tarefa2_bpe_training.py  <- Tarefa 2: merge_vocab + loop BPE
  tarefa3_wordpiece.py     <- Tarefa 3: tokenizacao WordPiece (Hugging Face)

Como rodar:
  python main.py
"""

from tarefa1_get_stats   import executar_tarefa1
from tarefa2_bpe_training import executar_tarefa2
from tarefa3_wordpiece   import executar_tarefa3


def main():
    """
    Executa as tres tarefas do laboratorio em ordem.

    Cada tarefa e isolada em seu proprio modulo e pode ser rodada
    de forma independente. Este main.py apenas as encadeia em sequencia
    para uma execucao completa do laboratorio.
    """
    cabecalho = "#" * 54

    print(cabecalho)
    print("  LABORATORIO DE NLP — BPE e WordPiece")
    print(cabecalho)

    # ------------------------------------------------------------------
    # Tarefa 1 — Calcula frequencia de pares adjacentes no vocabulario
    # ------------------------------------------------------------------
    executar_tarefa1()

    # ------------------------------------------------------------------
    # Tarefa 2 — Aplica merges BPE iterativamente (K=5)
    # ------------------------------------------------------------------
    executar_tarefa2()

    # ------------------------------------------------------------------
    # Tarefa 3 — Tokeniza texto com WordPiece via Hugging Face
    # ------------------------------------------------------------------
    executar_tarefa3()

    # Mensagem de encerramento
    print("\n" + "#" * 54)
    print("  Laboratorio concluido com sucesso.")
    print("#" * 54 + "\n")


if __name__ == "__main__":
    main()
