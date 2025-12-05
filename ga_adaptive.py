import numpy as np
import random
import copy
from dataclasses import dataclass
from typing import List, Tuple

# --- 1. Módulo de Lógica Fuzzy (Inalterado) ---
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


# --- 2. Estrutura do Problema (Inalterado) ---
@dataclass
class Task:
    id: int
    processing_times: List[List[FuzzyNumber]] 
    due_date: FuzzyNumber
    stages: List[int] 

class PMCUProblem:
    def __init__(self, tasks, num_stages, num_equipment_per_stage):
        self.tasks = tasks
        self.num_stages = num_stages
        self.num_equipment = num_equipment_per_stage 
        self.decision_points = sum(len(t.stages) for t in tasks)

# --- 3. Classe GA-SLHH Adaptativo [MODIFIED] ---

class AdaptiveGASLHH:
    def __init__(self, problem, pop_size=30, max_iter=150, 
                 pc_start=0.8, pm_start=0.1):
        self.problem = problem
        self.pop_size = pop_size
        self.max_iter = max_iter
        
        # [NEW] Parâmetros Adaptativos e Limites
        self.pc = pc_start
        self.pm = pm_start
        self.pc_bounds = (0.5, 0.95) # Min/Max Crossover
        self.pm_bounds = (0.01, 0.3) # Min/Max Mutation
        
        # [NEW] Controle de Estagnação
        self.stagnation_counter = 0
        self.stagnation_limit = 10 # Gerações sem melhoria para ajustar params
        self.cataclysm_limit = 25  # Gerações para reinjeção total
        
        self.num_rules = 14 
        self.chromosome_len = problem.decision_points
        self.learning_matrix = np.full((self.chromosome_len, self.num_rules), 1.0/self.num_rules)
        self.hist_best_matrix = np.zeros((self.chromosome_len, self.num_rules))
        
    def initialize_population(self, size=None):
        s = size if size else self.pop_size
        return np.random.rand(s, self.chromosome_len)

    def decode_chromosome_to_rules(self, population, use_learning=False):
        rules_pop = []
        for chrom in population:
            rules = []
            for i, gene in enumerate(chrom):
                if use_learning:
                    probs = self.learning_matrix[i] / self.learning_matrix[i].sum()
                    selected_rule = np.random.choice(range(self.num_rules), p=probs)
                else:
                    selected_rule = int(gene * self.num_rules)
                    if selected_rule >= self.num_rules: selected_rule = self.num_rules - 1
                rules.append(selected_rule)
            rules_pop.append(rules)
        return rules_pop

    # [MODIFIED] Aceita pesos dinâmicos
    def evaluate_fitness(self, rules_pop, w1, w2):
        fitness_values = []
        
        for rules in rules_pop:
            # Simulação Dummy (na prática, usaria a simulação real)
            # Adicionei variabilidade baseada na regra para o fitness não ser estático no teste
            dummy_noise = sum(rules) * 0.01 
            
            f1_val = FuzzyNumber(100, 110, 120) 
            f2_val = 0.5 
            
            # Função Objetivo Eq (7) com Pesos Dinâmicos
            # w1 -> Peso Makespan, w2 -> Peso Agreement Index
            f_val = w1 * (0.5 + dummy_noise) + w2 * (1.0 / (f2_val + 0.001))
            
            fitness_values.append(f_val)
            
        return np.array(fitness_values)

    def selection_roulette(self, population, fitness):
        inv_fitness = 1.0 / (fitness + 1e-6)
        probs = inv_fitness / inv_fitness.sum()
        indices = np.random.choice(range(len(population)), size=self.pop_size, p=probs)
        return population[indices]

    def crossover_uniform(self, parent1, parent2):
        mask = np.random.randint(0, 2, size=self.chromosome_len)
        offspring1 = np.where(mask, parent1, parent2)
        offspring2 = np.where(mask, parent2, parent1)
        return offspring1, offspring2

    def mutation_multipoint(self, individual):
        # [MODIFIED] Usa o self.pm dinâmico
        for i in range(self.chromosome_len):
            if random.random() < self.pm:
                individual[i] = random.random() 
        return individual

    def update_learning_mechanism(self, rules_pop, fitness, iter_num):
        # (Lógica inalterada, apenas adaptada ao contexto)
        current_counts = np.zeros((self.chromosome_len, self.num_rules))
        sorted_idx = np.argsort(fitness)
        best_indices = sorted_idx[:self.pop_size//2]
        
        for idx in best_indices:
            rule_seq = rules_pop[idx]
            for pos, rule in enumerate(rule_seq):
                current_counts[pos][rule] += 1
                
        row_sums = current_counts.sum(axis=1, keepdims=True)
        mu_cur = np.divide(current_counts, row_sums, out=np.zeros_like(current_counts), where=row_sums!=0)

        self.hist_best_matrix += current_counts
        row_sums_hist = self.hist_best_matrix.sum(axis=1, keepdims=True)
        mu_his = np.divide(self.hist_best_matrix, row_sums_hist, out=np.zeros_like(self.hist_best_matrix), where=row_sums_hist!=0)

        factor = iter_num / self.max_iter
        self.learning_matrix = (factor * mu_his) + ((1 - factor) * mu_cur)

    # [NEW] Método para calcular pesos dinâmicos
    def get_dynamic_weights(self, iter_num):
        # Estratégia: Começa focado em Makespan (w1 alto), termina balanceado
        # Ex: w1 vai de 0.8 até 0.5
        progress = iter_num / self.max_iter
        w1 = 0.8 - (0.3 * progress) 
        w2 = 1.0 - w1
        return w1, w2

    # [NEW] Método Central de Adaptação
    def adapt_parameters(self, improvement_made):
        if not improvement_made:
            self.stagnation_counter += 1
            
            # Regra: Se estagnar, aumenta mutação, diminui crossover
            # (Promove exploração para sair do ótimo local)
            self.pm = min(self.pm_bounds[1], self.pm * 1.05)
            self.pc = max(self.pc_bounds[0], self.pc * 0.95)
        else:
            self.stagnation_counter = 0 # Reset
            
            # Regra: Se melhorar, aumenta crossover, diminui mutação
            # (Promove convergência/explotação)
            self.pm = max(self.pm_bounds[0], self.pm * 0.95)
            self.pc = min(self.pc_bounds[1], self.pc * 1.05)

    # [NEW] Reinjeção de Diversidade (Cataclismo)
    def diversity_reinjection(self, population, fitness):
        # Se estagnação for crítica
        if self.stagnation_counter >= self.cataclysm_limit:
            print(f"  >>> ALERTA: Estagnação Crítica ({self.stagnation_counter} iters). Executando Reinjeção de Diversidade.")
            
            # 1. Elitismo: Mantém os top 10%
            num_elite = int(self.pop_size * 0.1)
            sorted_idx = np.argsort(fitness)
            elite_pop = population[sorted_idx[:num_elite]]
            
            # 2. Novos: Gera 90% aleatórios
            num_new = self.pop_size - num_elite
            new_blood = self.initialize_population(size=num_new)
            
            # 3. Substitui população
            new_population = np.vstack((elite_pop, new_blood))
            
            # 4. Reset parcial de parâmetros para evitar nova estagnação imediata
            self.stagnation_counter = 0
            self.pm = (self.pm_bounds[0] + self.pm_bounds[1]) / 2 # Reseta PM para média
            
            return new_population
        
        return population

    def run(self):
        P = self.initialize_population()
        best_solution = None
        best_fitness = float('inf')
        
        print(f"Iniciando GA-SLHH Adaptativo.")
        print(f"Params Iniciais: PC={self.pc}, PM={self.pm}")

        for i in range(self.max_iter):
            # 1. Definição de Pesos Dinâmicos
            w1, w2 = self.get_dynamic_weights(i)
            
            # 2. Decodificação e Avaliação
            rules_pop_init = self.decode_chromosome_to_rules(P, use_learning=False)
            fitness = self.evaluate_fitness(rules_pop_init, w1, w2)
            
            # 3. Monitoramento de Melhoria
            min_fit_idx = np.argmin(fitness)
            current_best_fit = fitness[min_fit_idx]
            
            improvement = False
            if current_best_fit < best_fitness:
                best_fitness = current_best_fit
                best_solution = rules_pop_init[min_fit_idx]
                improvement = True
            
            # 4. Adaptação de Parâmetros e Reinjeção [NEW]
            self.adapt_parameters(improvement)
            P = self.diversity_reinjection(P, fitness) # Pode alterar P drasticamente
            
            # Se houve reinjeção, reavaliar fitness para seleção correta
            if self.stagnation_counter == 0 and not improvement and i > 0:
                 # Significa que houve reset por cataclismo
                 rules_pop_temp = self.decode_chromosome_to_rules(P, use_learning=False)
                 fitness = self.evaluate_fitness(rules_pop_temp, w1, w2)

            # 5. Aprendizado (Self-Learning)
            # Precisamos re-decodificar caso P tenha mudado na reinjeção
            rules_pop_current = self.decode_chromosome_to_rules(P, use_learning=False)
            self.update_learning_mechanism(rules_pop_current, fitness, i)
            
            # 6. Seleção
            parents = self.selection_roulette(P, fitness)
            
            # 7. Operadores Genéticos (usando self.pc e self.pm dinâmicos)
            offspring = []
            for j in range(0, self.pop_size, 2):
                p1, p2 = parents[j], parents[min(j+1, self.pop_size-1)]
                
                # Crossover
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

            # 8. Split Population (Híbrido Genético + Aprendizado)
            split_point = self.pop_size // 2
            
            # Gera indivíduos baseados no conhecimento aprendido (Learning Matrix)
            sub_pop_II = []
            for _ in range(self.pop_size - split_point):
                new_chrom = []
                for pos in range(self.chromosome_len):
                    probs = self.learning_matrix[pos] / self.learning_matrix[pos].sum()
                    chosen_rule = np.random.choice(range(self.num_rules), p=probs)
                    float_val = (chosen_rule + 0.5) / self.num_rules
                    new_chrom.append(float_val)
                sub_pop_II.append(new_chrom)
            
            P = np.vstack((P_next[:split_point], np.array(sub_pop_II)))
            
            if i % 10 == 0:
                print(f"Iter {i}: Fit={best_fitness:.4f} | PC={self.pc:.2f} PM={self.pm:.2f} | Stag={self.stagnation_counter} | W1={w1:.2f}")

        return best_solution, best_fitness

# --- 4. Execução ---
if __name__ == "__main__":
    t1 = Task(1, [], FuzzyNumber(50, 60, 70), [0, 1, 2, 0, 1]) # Mais estágios para aumentar complexidade
    t2 = Task(2, [], FuzzyNumber(40, 50, 60), [0, 1, 2, 1, 0])
    
    problem_instance = PMCUProblem([t1, t2], num_stages=3, num_equipment_per_stage=[2, 2, 2])
    
    # Executa GA Adaptativo
    ga_adaptive = AdaptiveGASLHH(problem_instance, pop_size=40, max_iter=100)
    best_rules, best_fit = ga_adaptive.run()
    
    print("\n--- Resultado Final ---")
    print(f"Melhor Fitness: {best_fit:.4f}")