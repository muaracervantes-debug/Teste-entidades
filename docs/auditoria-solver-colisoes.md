# Auditoria do solver de colisões — descobertas e plano

**Repositório:** `muaracervantes-debug/Teste-entidades`  
**Branch:** `experiment/gpu-simulation`  
**Objetivo do projeto:** permitir que 100.000 entidades coexistam e sejam simuladas simultaneamente na GPU, com resultados fisicamente coerentes, estabilidade e desempenho.  
**Estado deste documento:** auditoria estática em andamento. As observações abaixo vêm da leitura do código e dos experimentos já registrados; hipóteses ainda precisam de testes antes de serem tratadas como bugs confirmados.

---

## 1. Regras de investigação

1. Não alterar o solver de produção só para forçar igualdade bit a bit entre CPU e GPU.
2. Não assumir que a CPU está correta apenas por ser a implementação de referência atual.
3. Separar divergência numérica, erro físico/matemático, erro de detecção, instabilidade e problema de desempenho.
4. Confirmar hipóteses com testes reproduzíveis e métricas independentes.
5. Preservar os experimentos existentes e não apagar diagnósticos úteis.
6. Registrar neste arquivo novas descobertas, evidências, decisões e itens pendentes.

## 2. Descobertas confirmadas por leitura do código

### 2.1 Precisão diferente entre detector e solver

Arquivos:
- `src/collision/detector.rs`
- `src/collision/solver.rs`

O detector calcula a sobreposição usando `f32`:
- diferença entre posições;
- soma dos raios;
- quadrados e comparação de distância.

A rotina `correct_pair_with_relaxation` converte posições e raios para `f64` e refaz a decisão de contato/penetração nessa precisão.

**Consequência:** perto do limite de contato, o detector e o solver podem discordar sobre se um par está sobreposto. Um par pode ser omitido pelo detector embora a comparação em `f64` indicasse penetração, ou pode ser detectado em `f32` e descartado pelo solver em `f64`.

**Classificação:** inconsistência real de precisão; impacto quantitativo ainda não medido. Não está demonstrado que seja a causa principal da divergência CPU/GPU.

### 2.2 Solver Jacobi

Arquivo: `src/collision/solver.rs`

A implementação:
- detecta contatos a cada iteração;
- captura um snapshot das posições, raios e massas inversas;
- calcula correções de todos os contatos com base nesse mesmo snapshot;
- acumula correções por entidade;
- aplica os deslocamentos simultaneamente;
- converte as posições finais para `f32`.

Não há normalização da correção pelo número/grau de contatos nem relaxamento nessa implementação.

**Risco a investigar:** em regiões densas, várias correções calculadas sobre o mesmo estado podem se somar e produzir sobrecorreção. Isso é uma propriedade possível do esquema Jacobi atual, não um bug comprovado. O grau máximo 9 observado em um cenário CSR anterior não representa necessariamente todos os cenários.

### 2.3 PBD sequencial e dependência da ordem

Arquivo: `src/collision/solver.rs`

O PBD:
- redetecta contatos em cada iteração;
- aplica correções par a par, sequencialmente;
- cada correção pode alterar a posição usada pelos contatos seguintes.

Portanto, a ordem da lista de contatos pode alterar o resultado. Isso é esperado em um método sequencial do tipo Gauss-Seidel e não constitui, isoladamente, um defeito.

O teste existente de cadeia de três entidades verifica redução de penetração, mas não estabelece convergência geral em cenas densas ou complexas.

### 2.4 Relaxed PBD

A implementação sequencial redetecta contatos em cada iteração e multiplica a correção por um fator de relaxamento validado no intervalo `(0, 1]`.

Os testes conhecidos cobrem principalmente casos isolados. Monotonicidade num par isolado não prova estabilidade ou convergência em redes densas de contatos.

### 2.5 HardBody

A implementação detecta os contatos uma vez e reutiliza essa lista durante as iterações. A penetração de cada par é recalculada quando ele é processado, mas contatos novos criados pelas correções não entram na lista daquela chamada.

O comportamento está documentado/intencional no código. Isso limita sua adequação como solver geral para cenas densas, a menos que testes do cenário-alvo demonstrem que é suficiente.

### 2.6 Tratamento de centros coincidentes

Na correção posicional e no cálculo da normal do solver de impulso, quando a distância entre centros é zero é usada uma normal fixa `(1, 0)`.

Isso evita divisão por zero e mantém determinismo, mas introduz uma direção preferencial. Em cenários com muitas entidades exatamente coincidentes, pode criar viés espacial. Ainda é necessário testar o comportamento em aglomerações coincidentes.

### 2.7 Validação de estado e índices

A correção posicional verifica se as posições resultantes são finitas. Entretanto, a inspeção realizada até agora não confirmou validação completa de todos os valores de entrada (por exemplo, raio, massa inversa e velocidade) em todos os caminhos públicos.

O acesso aos agentes por índices de pares pressupõe pares válidos e ordenados. Os detectores internos parecem produzir pares normalizados, mas a trait de detector pode permitir implementações externas. É necessário confirmar a visibilidade da API e os invariantes garantidos antes de classificar isso como vulnerabilidade prática.

### 2.8 Solver de impulso

Arquivo: `src/collision/solver.rs`

O solver:
- detecta contatos uma vez no início da chamada;
- calcula impulsos de velocidade com base nas normais dos contatos;
- só aplica impulso normal quando os corpos estão se aproximando;
- limita o impulso tangencial por atrito de Coulomb;
- trata corpos estáticos como velocidade zero e não os atualiza;
- não corrige diretamente a penetração posicional.

A ausência de correção posicional não é necessariamente um erro: o solver de impulso pode ser uma etapa de um pipeline maior. Ainda falta confirmar a ordem e a composição reais das etapas no caminho de execução do jogo.

Os testes já identificados cobrem colisões isoladas e alguns casos estáticos/separando, mas ainda faltam testes robustos de conservação de momento, energia, massas diferentes e contatos simultâneos.

### 2.9 Integração do mundo e timestep

Arquivos:
- `src/core/world.rs`
- `src/core/timestep.rs`

A integração atual usa Euler explícito:
`position + velocity * dt`, em `f32`.

Corpos estáticos não são movidos. A atualização valida resultados finitos e evita atualização parcial do mundo em caso de erro. O timestep valida `dt` finito e positivo; o padrão observado é `1/60`.

Não foi identificado até agora um erro óbvio nessa integração, mas ainda falta confirmar o pipeline que a invoca e como as velocidades são atualizadas após correções posicionais.

### 2.10 Métricas não são um oráculo independente

Arquivo: `src/metrics.rs`

As métricas usam o detector para obter a lista de pares e depois calculam penetração em `f64`. Portanto, se o detector em `f32` omitir um par, as métricas também não o contabilizam.

As métricas existentes são úteis para acompanhar a implementação, mas não são uma referência independente para validar a completude da detecção. Precisamos de um oráculo brute-force próprio em `f64` para cenas pequenas de teste.

---

## 3. Experimentos CPU/GPU já realizados

### 3.1 CSR

Em um cenário auditado:
- 100.000 entidades;
- 412.664 contatos;
- 825.328 vizinhos direcionados;
- grau máximo observado: 9;
- sem índices inválidos;
- sem offsets não monotônicos;
- sem overflow de `i32`.

Isso valida a estrutura CSR naquele cenário, não prova correção para todas as distribuições possíveis.

### 3.2 Divergências de ponto flutuante

Os probes anteriores observaram:
- `dx`, `dy`, quadrados e `distance_squared` frequentemente iguais entre CPU e GPU;
- `distance` frequentemente com divergência de 1 ULP;
- divergências subsequentes em normais, penetração, correção e deslocamento.

Isso sugere amplificação de pequenas diferenças numéricas ao longo das etapas, mas não identifica sozinho qual implementação está matematicamente correta.

### 3.3 Políticas de arredondamento

Foram comparadas políticas como `nearest_away`, `nearest_even`, `truncate` e `epsilon_002`. Nenhuma resolveu de forma geral as divergências observadas.

### 3.4 Divisão refinada

O probe de divisão indicou que `refined_2` reduziu significativamente divergências em operações isoladas, mantendo no máximo 1 ULP nos conjuntos medidos. Isso ainda não demonstra que a troca melhora o solver completo, nem justifica alterar o solver de produção.

### 3.5 Probe de matemática do solver

Há experimentos de candidatos `sqrt_only`, `normal_only` e `combined` em andamento no histórico da branch. Seus resultados completos precisam ser recuperados e avaliados antes de qualquer decisão.

---

## 4. Hipóteses prioritárias ainda não comprovadas

1. **Sobrecorreção do Jacobi em cenas densas:** medir por iteração a penetração máxima/média, deslocamento máximo e oscilação.
2. **Viés de normal fixa em centros coincidentes:** testar grupos de entidades coincidentes e quase coincidentes.
3. **Divergência de classificação f32/f64:** construir pares exatamente próximos do limite e comparar detector, solver e oráculo independente.
4. **Sensibilidade à ordem no PBD:** permutar a ordem de contatos em cenas de cadeia, grade e cluster.
5. **Pipeline de velocidades:** confirmar se correções posicionais são refletidas nas velocidades e em que ordem o solver de impulso é chamado.
6. **Invariantes dos agentes:** confirmar validação de raio, massa inversa, posições e velocidades na criação e nas APIs públicas.
7. **Completude do broad phase:** verificar spatial hash contra brute force independente em cenas pequenas, incluindo coordenadas negativas, limites de célula, raios variados e casos de fronteira.
8. **Comportamento em sequências longas:** medir estabilidade ao longo de muitas iterações e frames, não apenas em um snapshot.

---

## 5. Plano de testes independentes

### 5.1 Oráculo de detecção

Implementar em testes um detector all-pairs independente em `f64`, para cenas pequenas. Comparar:
- brute force de produção;
- spatial hash;
- lista de contatos do solver;
- oráculo independente.

Incluir pares tangentes, quase tangentes, ligeiramente sobrepostos, posições negativas e raios diferentes.

### 5.2 Casos analíticos de correção posicional

Criar testes para:
- dois discos dinâmicos de massas iguais;
- massas em proporções diferentes;
- um dinâmico e um estático;
- ambos estáticos;
- centros coincidentes;
- raio zero, se permitido pela API.

Medir penetração residual, deslocamentos e centro de massa.

### 5.3 Casos de múltiplos contatos

Criar cenas reproduzíveis:
- cadeia linear;
- grade compacta;
- cluster denso;
- estrela (uma entidade com muitos vizinhos);
- massas/raios variados;
- entidades inicialmente coincidentes.

Guardar curvas de qualidade por iteração, não apenas o valor final.

### 5.4 Impulso

Testar colisões isoladas e simultâneas, com massas diferentes e coeficientes de restituição/fricção variados. Medir momento linear e energia cinética antes/depois, respeitando o trabalho externo e a dissipação esperada pelo atrito/restituição.

### 5.5 Longa duração e escala

Depois de validar casos pequenos, executar sequências longas e cenários maiores, registrando:
- NaN/Inf;
- índices inválidos;
- contatos perdidos;
- penetração máxima e média;
- deslocamento máximo por iteração;
- tempo de broad phase e solver;
- uso de memória e limites de buffers.

---

## 6. Decisões atuais

- Nenhuma regra de arredondamento foi alterada no solver de produção.
- Nenhuma alteração do solver de produção foi autorizada ou feita como parte desta auditoria.
- Não declarar a CPU como verdade de referência até concluir os testes matemáticos independentes.
- Não perseguir igualdade bit a bit como objetivo primário; priorizar correção, estabilidade e desempenho.
- A decisão entre corrigir incrementalmente ou reescrever o solver GPU deve vir depois dos testes e da confirmação do pipeline.

---

## 7. Próximas inspeções no código

- `src/core/agent.rs`: invariantes e validação dos agentes.
- `src/core/generation.rs`: distribuição e parâmetros dos cenários.
- `src/collision/spatial_hash.rs` e `src/collision/brute_force.rs`: correção do broad phase.
- Entrypoints/engine/benchmark: ordem real de integração, detecção, solver posicional, impulso e atualização de velocidade.
- Testes existentes: identificar lacunas e reaproveitar fixtures.

**Atualização contínua:** acrescentar abaixo novas evidências, resultados de testes, arquivos/linhas relevantes, decisões e itens resolvidos. Distinguir sempre observação confirmada de hipótese.


## 8. Inspeção adicional: agentes, cenários e broad phase

### 8.1 Invariantes de Agent e mutabilidade

Arquivo: `src/core/agent.rs`

Os construtores `try_new` e `try_new_with_velocity` validam:
- posição e velocidade finitas;
- raio finito e não negativo;
- massa inversa finita e não negativa.

`inverse_mass == 0` representa agente estático.

**Ponto importante:** todos os campos de `Agent` são públicos e mutáveis. Portanto, as garantias do construtor não são invariantes permanentes: código consumidor pode alterar posição, velocidade, raio ou massa inversa depois da criação. Além disso, `World::new` aceita um vetor de agentes sem revalidá-los. O solver deve ou documentar a precondição de estado válido, ou validar dados antes de usá-los em caminhos públicos. A auditoria ainda precisa verificar o contrato de `World::agents_mut`.

### 8.2 Cenários de geração

Arquivos:
- `src/core/generation.rs`
- `src/scenarios.rs`

A geração uniforme é determinística por seed, usa ChaCha8 e posiciona centros com margem igual ao raio dentro dos limites. Sobreposições são permitidas intencionalmente.

Os cenários disponíveis são:
- `UniformDistribution`: distribuição no mundo inteiro;
- `HighDensity`: distribuição dentro da região central que corresponde a metade da largura e altura do mundo;
- `InitialOverlap`: grade com espaçamento de 1,5 raio, portanto vizinhos horizontais/verticais começam sobrepostos;
- `HeadOnCollision`: duas fileiras alternadas com velocidades horizontais opostas.

**Limitação dos benchmarks atuais:** o benchmark padrão usa `UniformDistribution`; ele não representa por si só o caso mais difícil de cluster/overlap. Para validar 100 mil entidades, precisamos rodar explicitamente os cenários de alta densidade e overlap inicial, e também cenários patológicos controlados (estrela, cadeia, coincidentes e massas variadas).

### 8.3 Spatial hash

Arquivo: `src/collision/spatial_hash.rs`

A implementação:
- insere o AABB completo de cada círculo em todas as células intersectadas;
- calcula coordenadas de célula com `floor` em `f64`, inclusive para coordenadas negativas;
- verifica overflow de coordenadas e de incremento de faixa;
- evita duplicar pares ao processá-los apenas na célula compartilhada que corresponde ao máximo dos mínimos de célula dos dois AABBs;
- aplica o mesmo predicado circular `overlaps` do detector brute-force;
- ordena os pares ao final.

Há testes de comparação com brute force para coordenadas negativas, raios variados, limites de célula, tangência, raio zero, AABBs grandes e múltiplas células.

**Limite da validação existente:** `BruteForceDetector` e `SpatialHashDetector` chamam a mesma função `overlaps`, que usa `f32`. Logo, esses testes validam a consistência do broad phase com o brute force atual, mas não validam a correção numérica do predicado de contato. Um oráculo independente em `f64` continua necessário.

**Risco de desempenho a medir:** o hash insere cada agente em todas as células cobertas pelo seu AABB. Um raio muito grande combinado com célula muito pequena pode gerar uma quantidade enorme de inserções e consumo de memória, mesmo sem muitos contatos reais. Não é uma falha de correção demonstrada, mas requer limites ou benchmark de pior caso se esses parâmetros puderem vir de dados externos.

### 8.4 Benchmark: o que mede e o que não mede

Arquivo: `src/benchmark.rs`

O benchmark padrão considera populações de 1k, 10k, 50k e 100k, mas usa um único cenário selecionado por configuração. Compara detector espacial e vários solvers posicionais.

Pontos positivos:
- cada solver parte de snapshot idêntico;
- warmups e repetições são configuráveis;
- qualidade é avaliada fora da janela cronometrada;
- tempos de solver incluem detecções internas, sem somar novamente a detecção isolada;
- memória estimada dos agentes é distinguida de RSS do processo.

Limitações:
- `ImpulseSolver` é excluído porque o benchmark atual é posicional e não modela timestep/integração;
- a qualidade final usa `evaluate_quality_transition`, que depende do detector e portanto herda a limitação f32 descrita acima;
- o benchmark compara solvers, mas não mede diretamente curvas de penetração por iteração;
- taxa equivalente de processamento não é FPS de renderização;
- o benchmark usa raio e massa inversa uniformes nos casos gerados.

### 8.5 Conclusão provisória sobre o broad phase

A leitura do spatial hash não revelou até agora um erro evidente na estratégia de cobertura de AABBs ou deduplicação. Os testes existentes dão boa cobertura para casos comuns e fronteiras. Porém, como o brute force de comparação compartilha o predicado f32, ainda não podemos declarar a detecção matematicamente validada. A próxima verificação deve comparar os pares produzidos pelo broad phase com um oráculo independente em f64 e incluir fuzzing determinístico de posições/raios/escala.

---

## 9. Revisão do que é efetivamente comprovado

- **Comprovado por código:** construtores de Agent validam dados; campos públicos permitem mutação posterior; World::new não revalida o vetor.
- **Comprovado por código:** brute force e spatial hash compartilham o mesmo predicado de overlap f32.
- **Comprovado por código:** spatial hash cobre AABBs completos e tem verificações de overflow de coordenadas/faixas.
- **Comprovado por código:** os cenários e benchmark atuais têm raio/massa uniformes; o cenário padrão do benchmark é UniformDistribution.
- **Não comprovado:** que o spatial hash perca pares em entradas válidas.
- **Não comprovado:** que o Jacobi seja instável em todos os cenários densos.
- **Não comprovado:** que a inconsistência f32/f64 seja a causa dominante dos erros CPU/GPU.
- **Não comprovado:** que a CPU ou a GPU atual represente a solução física correta.

## 10. Próxima etapa concreta

1. Localizar o código de aplicação/runner para confirmar se existe pipeline que chama integração, solver posicional e impulso; a biblioteca atual não demonstra sozinha a ordem de execução do jogo.
2. Criar o oráculo all-pairs em f64 para testes pequenos, sem reutilizar `overlaps`.
3. Comparar spatial hash e brute force contra esse oráculo.
4. Adicionar testes analíticos de conservação de centro de massa e momento para pares isolados.
5. Adicionar cenários de cluster/estrela/coincidentes e curvas de qualidade por iteração.
