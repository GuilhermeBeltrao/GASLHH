import numpy as np
import random
import copy
from dataclasses import dataclass
from typing import List, Tuple

# --- 1. Módulo de Lógica Fuzzy (Triangular Fuzzy Numbers - TFNs) ---
# Referência: Seção 3.2.1 e Tabela 2 

class FuzzyNumber: 
    def __init__(self, a, b, c):
        self.val = np.array([a, b, c], dtype=float)

    def __repr__(self):
        return f"({self.val[0]:.1f}, {self.val[1]:.1f}, {self.val[2]:.1f})"

    def __add__(self, other):
        # Operação de Soma Fuzzy
        return FuzzyNumber(*(self.val + other.val))

    def max_fuzzy(self, other):
        # Operação V(max)
        return FuzzyNumber(*(np.maximum(self.val, other.val)))
    
    def area(self):
        # Área aproximada para cálculo do Agreement Index
        # Assumindo base * altura / 2, onde altura é 1.0
        return (self.val[2] - self.val[0]) * 1.0 / 2.0

    def ranking_score(self):
        # Criterion 1: Centro de gravidade (Tabela 2)
        return (self.val[0] + 2 * self.val[1] + self.val[2]) / 4

    def __lt__(self, other):
        # Lógica de comparação baseada nos critérios da Tabela 2
        if self.ranking_score() != other.ranking_score():
            return self.ranking_score() < other.ranking_score()
        # Criterion 2: Moda (b)
        if self.val[1] != other.val[1]:
            return self.val[1] < other.val[1]
        # Criterion 3: Divergência (c - a)
        return (self.val[2] - self.val[0]) < (other.val[2] - other.val[0])

# --- 2. Estrutura do Problema e LLHs ---

@dataclass
class Task:
    id: int
    processing_times: List[List[FuzzyNumber]] # [stage][equipment_idx]
    due_date: FuzzyNumber
    stages: List[int] # Lista de estágios que a tarefa deve passar

class PMCUProblem:
    def __init__(self, tasks, num_stages, num_equipment_per_stage):
        self.tasks = tasks
        self.num_stages = num_stages
        self.num_equipment = num_equipment_per_stage # Lista com qtd equip por estagio
        # Total de pontos de decisão = tarefas * estágios (simplificação)
        self.decision_points = sum(len(t.stages) for t in tasks)

    # Low-Level Heuristics (LLH) - Tabela 5 
    # Retorna o índice da tarefa escolhida da lista de disponíveis
    def apply_rule(self, rule_idx, available_tasks, current_time):
        if not available_tasks:
            return None
        
        # Implementação simplificada de algumas regras principais para demonstração
        # 0: FIFO (First In First Out - ordem original)
        if rule_idx == 0:
            return available_tasks[0]
        
        # 1: SPT (Shortest Processing Time - usando valor esperado)
        elif rule_idx == 1:
            best_task = min(available_tasks, key=lambda t: t['avg_proc_time'])
            return best_task
            
        # 13: Random
        elif rule_idx == 13:
            return random.choice(available_tasks)
        
        # Para demonstração, outras regras mapeiam para FIFO ou Random 
        # (implementar as 14 requer estado complexo de simulação global)
        else:
            return available_tasks[0]

# --- 3. Classe Principal GA-SLHH ---
# Referência: Algoritmo 1 e Fluxograma (Fig 9) 

class GASLHH:
    def __init__(self, problem, pop_size=30, max_iter=150, pc=0.8, pm=0.1):
        self.problem = problem
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.pc = pc # Crossover rate
        self.pm = pm # Mutation rate
        self.num_rules = 14 # Total de regras LLH
        self.chromosome_len = problem.decision_points
        
        # Matrizes de aprendizagem (Equações 15-18) 
        # Probabilidade de escolher a regra h na posição q
        self.learning_matrix = np.full((self.chromosome_len, self.num_rules), 1.0/self.num_rules)
        self.hist_best_matrix = np.zeros((self.chromosome_len, self.num_rules))
        
    def initialize_population(self):
        # Inicialização randômica uniforme (0, 1) 
        return np.random.rand(self.pop_size, self.chromosome_len)

    def decode_chromosome_to_rules(self, population, use_learning=False):
        # Converte float (genótipo) para índice de regra (fenótipo)
        # Se use_learning=True, usa a matriz de probabilidade aprendida
        rules_pop = []
        
        for chrom in population:
            rules = []
            for i, gene in enumerate(chrom):
                if use_learning:
                    # Roleta baseada na matriz de aprendizado 
                    probs = self.learning_matrix[i]
                    # Normaliza
                    probs = probs / probs.sum()
                    selected_rule = np.random.choice(range(self.num_rules), p=probs)
                else:
                    # Roleta uniforme baseada no valor do gene (Divisão igual do intervalo [0,1])
                    # Como na Fig 6 
                    selected_rule = int(gene * self.num_rules)
                    if selected_rule >= self.num_rules: selected_rule = self.num_rules - 1
                rules.append(selected_rule)
            rules_pop.append(rules)
        return rules_pop

    def evaluate_fitness(self, rules_pop):
        fitness_values = []
        obj_f1 = [] # Makespan
        obj_f2 = [] # Agreement Index
        
        # Decodificação e cálculo de fitness (Simplificado)
        # Na prática, aqui rodaria a simulação de agendamento completa (Tabela 6)
        for rules in rules_pop:
            # Simulação dummy para obter F1 e F2
            # Substituir pela lógica real de agendamento usando FuzzyNumber
            f1_val = FuzzyNumber(100, 110, 120) # Exemplo
            f2_val = 0.5 # Exemplo AI
            
            # Normalização e função objetivo Eq (7) 
            # Assumindo pesos w1=0.5, w2=0.5
            w1, w2 = 0.5, 0.5
            # Normalização fictícia (precisa de min/max da população)
            f_val = w1 * 0.5 + w2 * (1.0 / (f2_val + 0.001))
            
            fitness_values.append(f_val)
            obj_f1.append(f1_val)
            obj_f2.append(f2_val)
            
        return np.array(fitness_values), obj_f1, obj_f2

    def selection_roulette(self, population, fitness):
        # Seleção por Roleta Eq (14) 
        # Fitness menor é melhor (minimização), então invertemos para probabilidade
        inv_fitness = 1.0 / (fitness + 1e-6)
        probs = inv_fitness / inv_fitness.sum()
        indices = np.random.choice(range(self.pop_size), size=self.pop_size, p=probs)
        return population[indices]

    def crossover_uniform(self, parent1, parent2):
        # Crossover Uniforme 
        mask = np.random.randint(0, 2, size=self.chromosome_len)
        offspring1 = np.where(mask, parent1, parent2)
        offspring2 = np.where(mask, parent2, parent1)
        return offspring1, offspring2

    def mutation_multipoint(self, individual):
        # Mutação Multi-ponto 
        # Perturbação em vários pontos
        for i in range(self.chromosome_len):
            if random.random() < self.pm:
                individual[i] = random.random() # Novo float aleatório
        return individual

    def update_learning_mechanism(self, rules_pop, fitness, iter_num):
        # Atualiza matrizes de probabilidade baseadas nas Equações (16)-(18) 
        
        # 1. Explorative Knowledge (População Atual)
        current_counts = np.zeros((self.chromosome_len, self.num_rules))
        # Seleciona os melhores (top 50%)
        sorted_idx = np.argsort(fitness) # menor fitness é melhor
        best_indices = sorted_idx[:self.pop_size//2]
        
        for idx in best_indices:
            rule_seq = rules_pop[idx]
            for pos, rule in enumerate(rule_seq):
                current_counts[pos][rule] += 1
                
        # Normaliza para obter mu_cur
        row_sums = current_counts.sum(axis=1, keepdims=True)
        mu_cur = np.divide(current_counts, row_sums, out=np.zeros_like(current_counts), where=row_sums!=0)

        # 2. Accumulative Knowledge (Histórico)
        # Adiciona contagem atual ao histórico (simplificação da inércia)
        self.hist_best_matrix += current_counts
        row_sums_hist = self.hist_best_matrix.sum(axis=1, keepdims=True)
        mu_his = np.divide(self.hist_best_matrix, row_sums_hist, out=np.zeros_like(self.hist_best_matrix), where=row_sums_hist!=0)

        # 3. Combinação (Eq 16)
        factor = iter_num / self.max_iter
        self.learning_matrix = (factor * mu_his) + ((1 - factor) * mu_cur)

    def run(self):
        # Passo 1: Inicialização
        P = self.initialize_population()
        best_solution = None
        best_fitness = float('inf')
        
        print(f"Iniciando GA-SLHH com {self.pop_size} indivíduos e {self.max_iter} iterações.")

        for i in range(self.max_iter):
            # Converter para LLH (Regras) - Inicialmente apenas roleta uniforme
            # Na iteração, parte da população virá do self-learning
            
            # Nesta implementação, a decodificação para fitness acontece internamente
            # mas para o self-learning precisamos das regras explícitas
            rules_pop_init = self.decode_chromosome_to_rules(P, use_learning=False)
            
            # Avaliação
            fitness, _, _ = self.evaluate_fitness(rules_pop_init)
            
            # Monitoramento do melhor
            min_fit_idx = np.argmin(fitness)
            if fitness[min_fit_idx] < best_fitness:
                best_fitness = fitness[min_fit_idx]
                best_solution = rules_pop_init[min_fit_idx]
            
            # Atualização do Mecanismo de Self-Learning 
            self.update_learning_mechanism(rules_pop_init, fitness, i)
            
            # Seleção
            parents = self.selection_roulette(P, fitness)
            
            # Crossover e Mutação para gerar P(i+1) temporário
            offspring = []
            for j in range(0, self.pop_size, 2):
                p1, p2 = parents[j], parents[min(j+1, self.pop_size-1)]
                if random.random() < self.pc:
                    c1, c2 = self.crossover_uniform(p1, p2)
                else:
                    c1, c2 = p1.copy(), p2.copy()
                
                # Mutação
                c1 = self.mutation_multipoint(c1)
                c2 = self.mutation_multipoint(c2)
                offspring.append(c1)
                offspring.append(c2)
            
            P_next = np.array(offspring)[:self.pop_size]

            # Divisão da População (Split) 
            # Metade gerada geneticamente (mantida), metade regenerada via Self-Learning
            split_point = self.pop_size // 2
            
            # Sub-population I: Mantém evolução genética normal (P_next[0:split])
            
            # Sub-population II: Regenerada baseada no conhecimento aprendido
            # Aqui geramos novos cromossomos que respeitem a distribuição aprendida
            # Como o cromossomo é float, fazemos engenharia reversa simples: 
            # escolhemos a regra pela prob aprendida e mapeamos de volta para um float correspondente
            sub_pop_II = []
            for _ in range(self.pop_size - split_point):
                new_chrom = []
                for pos in range(self.chromosome_len):
                    # Escolhe regra baseada na matriz aprendida
                    probs = self.learning_matrix[pos]
                    probs /= probs.sum()
                    chosen_rule = np.random.choice(range(self.num_rules), p=probs)
                    
                    # Converte de volta para float representativo (centro do intervalo da roleta)
                    # Intervalo da regra r é [r/14, (r+1)/14]
                    float_val = (chosen_rule + 0.5) / self.num_rules
                    new_chrom.append(float_val)
                sub_pop_II.append(new_chrom)
            
            # Combina as populações
            P = np.vstack((P_next[:split_point], np.array(sub_pop_II)))
            
            if i % 10 == 0:
                print(f"Iteração {i}: Melhor Fitness = {best_fitness:.4f}")

        return best_solution, best_fitness

# --- 4. Exemplo de Execução (Dummy Data) ---

if __name__ == "__main__":
    # Criação de dados fictícios para teste
    # Tarefa: id, tempos fuzzy, due date, estagios
    t1 = Task(1, [], FuzzyNumber(50, 60, 70), [0, 1, 2])
    t2 = Task(2, [], FuzzyNumber(40, 50, 60), [0, 1, 2])
    
    # Instância do problema
    # 2 Tarefas, 3 Estágios, lista de qtd de equipamentos
    problem_instance = PMCUProblem([t1, t2], num_stages=3, num_equipment_per_stage=[2, 2, 2])
    
    # Inicializa Algoritmo
    ga_slhh = GASLHH(problem_instance, pop_size=20, max_iter=50)
    
    # Executa
    best_rules, best_fit = ga_slhh.run()
    
    print("\n--- Resultado Final ---")
    print(f"Melhor Fitness Encontrado: {best_fit}")
    print(f"Sequência de Regras (LLH) para a melhor solução: {best_rules}")