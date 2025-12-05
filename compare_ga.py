import numpy as np
import random
import matplotlib.pyplot as plt # Opcional, para visualização se desejar
from ga_article import GASLHH, Task, FuzzyNumber, PMCUProblem
from ga_adaptive import AdaptiveGASLHH
# ... (Certifique-se de que as classes GASLHH e AdaptiveGASLHH estão definidas acima) ...

def run_benchmark():
    # --- 1. Definição do Cenário Comum (Input Data Fixos) ---
    print("--- 1. Gerando Dados de Entrada Comuns ---")
    
    # Tarefas com complexidade média
    t1 = Task(1, [], FuzzyNumber(50, 60, 70), [0, 1, 2, 0, 1]) 
    t2 = Task(2, [], FuzzyNumber(40, 50, 60), [0, 1, 2, 1, 0])
    t3 = Task(3, [], FuzzyNumber(80, 90, 100), [2, 1, 0, 2]) # Tarefa extra
    
    tasks = [t1, t2, t3]
    num_stages = 3
    eq_per_stage = [2, 2, 2]
    
    problem_instance = PMCUProblem(tasks, num_stages, eq_per_stage)
    
    # Parâmetros gerais
    POP_SIZE = 40
    MAX_ITER = 100
    
    # --- 2. Execução do GA Padrão (Estático) ---
    print("\n>>> Rodando GA Padrão (Static)...")
    # Fixar seed para garantir que o ponto de partida da população seja similar (opcional)
    np.random.seed(42) 
    random.seed(42)
    
    ga_standard = GASLHH(problem_instance, pop_size=POP_SIZE, max_iter=MAX_ITER)
    # Nota: Certifique-se que a classe GASLHH original está no código
    sol_std, fit_std = ga_standard.run()
    
    # --- 3. Execução do GA Adaptativo ---
    print("\n>>> Rodando GA Adaptativo...")
    # Resetar a seed para que a população inicial seja A MESMA do teste anterior
    np.random.seed(42)
    random.seed(42)
    
    ga_adaptive = AdaptiveGASLHH(problem_instance, pop_size=POP_SIZE, max_iter=MAX_ITER)
    sol_adapt, fit_adapt = ga_adaptive.run()

    # --- 4. Comparativo Final ---
    print("\n" + "="*40)
    print("RESUMO DO BENCHMARK")
    print("="*40)
    print(f"{'Algoritmo':<20} | {'Melhor Fitness':<15} | {'Melhoria (%)'}")
    print("-" * 50)
    
    print(f"{'GA Padrão':<20} | {fit_std:.5f}")
    print(f"{'GA Adaptativo':<20} | {fit_adapt:.5f}")
    
    if fit_adapt < fit_std:
        improvement = ((fit_std - fit_adapt) / fit_std) * 100
        print(f"\nCONCLUSÃO: O Adaptativo venceu por {improvement:.2f}%")
    elif fit_std < fit_adapt:
        print("\nCONCLUSÃO: O Padrão venceu (Isso pode ocorrer em runs curtas ou simples)")
    else:
        print("\nCONCLUSÃO: Empate Técnico")

if __name__ == "__main__":
    run_benchmark()