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


## 11. Inspeção dos executáveis e do experimento GPU

Arquivos:
- `src/main.rs`
- `src/bin/gpu_overlap_resolution.rs`
- `src/core/mod.rs`
- `src/collision/mod.rs`

### 11.1 Ainda não existe um pipeline completo do jogo nesta branch

O `src/main.rs` atual:
- gera um mundo inicial;
- cria um snapshot;
- imprime população, seed e timestep;
- no modo benchmark, executa a matriz de benchmarks estáticos.

Ele não executa um loop contínuo de frames nem encadeia integração, solver posicional e solver de impulso. Os módulos `core` e `collision` são uma biblioteca/laboratório de simulação; a ordem real do futuro jogo ainda não está implementada/demonstrada neste entrypoint.

**Implicação:** não podemos avaliar a física completa do jogo apenas olhando para `World::integrate` ou `ImpulseSolver`. Primeiro precisamos definir e testar explicitamente o pipeline temporal que o jogo usará.

### 11.2 Escopo do executável `gpu_overlap_resolution`

O executável `src/bin/gpu_overlap_resolution.rs` é um experimento específico de correção posicional Jacobi:
- populações 1k, 10k, 50k e 100k;
- oito iterações;
- raio e diâmetro constantes;
- massa efetiva uniforme (o shader divide a correção igualmente entre os dois agentes);
- fator de relaxamento constante;
- conjunto de contatos construído inicialmente e convertido em adjacência CSR;
- shader acumula correções por agente e depois aplica as posições.

Ele não é ainda um simulador completo de entidades: não inclui integração por velocidade, massa variável, gravidade/aceleração, resposta de impulso ou atualização de velocidades.

### 11.3 Regra de normal para distâncias quase nulas no shader

No WGSL de `gpu_overlap_resolution.rs`, a normal é calculada pela divisão por distância somente quando `distance_squared > 1e-12`. Abaixo desse limite, o shader escolhe uma direção determinística baseada nos índices do par, alternando eixo e sinal.

Já a correção posicional CPU em `src/collision/solver.rs` usa a normal geométrica sempre que `distance > 0`, mesmo que seja extremamente pequena; usa `(1, 0)` somente quando a distância é exatamente zero.

**Conclusão:** as regras não são equivalentes para pares com distância positiva muito pequena (até aproximadamente `1e-6` na unidade de mundo) e também não são equivalentes para centros exatamente coincidentes. Isso é uma diferença algorítmica, não apenas uma diferença de arredondamento. Seu impacto depende de quantos desses pares existem nos cenários medidos; precisa ser quantificado antes de mudar qualquer regra.

### 11.4 O conjunto de contatos é congelado no experimento GPU

O CSR é construído a partir dos contatos iniciais e reutilizado nas oito iterações. Assim, pares que se tornam sobrepostos durante a resolução mas não estavam no conjunto inicial não são adicionados. Isso difere do `PbdSolver` e do `JacobiPositionalCorrectionSolver` CPU da biblioteca, que chamam o detector novamente a cada iteração.

O comportamento pode ser uma escolha de desempenho para esse experimento, mas limita a comparação com um solver CPU que redetecta a cada iteração. A comparação só é justa se ambos usarem o mesmo conjunto de contatos em cada etapa, ou se a diferença for explicitamente parte do que está sendo avaliado.

### 11.5 Efeito na interpretação dos resultados anteriores

Resultados de `gpu_overlap_resolution` devem ser interpretados como comparação de um kernel Jacobi com contatos iniciais congelados, raio/massa uniformes e política própria para distâncias quase nulas. Eles não devem ser tratados automaticamente como validação do pipeline CPU completo ou como evidência final de correção física do futuro jogo.

---

## 12. Próxima investigação

A próxima leitura deve concentrar-se em:
1. comparar precisamente a implementação CPU de referência dentro de `gpu_overlap_resolution.rs` com o shader, incluindo acumulação, quantização e atualização;
2. localizar e documentar os outros binários GPU e separar broad phase, narrow phase, movimento e resolução;
3. definir o pipeline mínimo de jogo (integrar → detectar → corrigir posições → resolver velocidades, ou outra ordem justificada);
4. estabelecer se o conjunto de contatos será reconstruído por iteração ou mantido por frame, com evidência de custo e qualidade.


## 13. Novas descobertas: contratos da API, atomicidade e resposta de impulso

### 13.1 Pares de colisão não são validados pelos solvers

Arquivos:
- `src/collision/pair.rs`
- `src/collision/detector.rs`
- `src/collision/solver.rs`

`CollisionPair::new` normaliza índices e rejeita pares com índice igual, mas os campos `a` e `b` são públicos. Um detector customizado pode construir diretamente `CollisionPair { a, b }` sem passar pelo construtor.

Os solvers usam `split_at_mut(pair.b)`, `left[pair.a]` e `right[0]` sem validar:
- `a < b`;
- `b < world.len()`;
- `a != b).

**Conclusão confirmada:** a trait pública `CollisionDetector` permite que uma implementação externa retorne pares malformados e cause panic em vez de retornar `SolverError`. Os detectores internos respeitam o contrato, então isso não demonstra falha nos cenários internos atuais. É, porém, uma fragilidade concreta da fronteira da API.

**Correção futura sugerida:** validar a lista de contatos na fronteira do solver (ou tornar a construção inválida impossível), retornando erro tipado. Não alterar agora sem decidir o contrato público.

### 13.2 Solvers não oferecem a mesma atomicidade que World::integrate

`World::integrate` calcula todas as novas posições primeiro e só depois modifica o mundo; se encontrar estado não finito, nenhuma posição é atualizada.

Os solvers, por outro lado, atualizam o mundo incrementalmente:
- PBD/Relaxed PBD/Positional Correction aplicam contato por contato;
- ImpulseSolver aplica impulso contato por contato;
- Jacobi calcula os deslocamentos de uma iteração e depois aplica agente por agente.

Se uma operação posterior retornar `NonFiniteCorrection` ou `NonFiniteImpulse`, alterações anteriores da mesma chamada podem já ter sido aplicadas. Portanto, o mundo pode ficar parcialmente atualizado após erro.

**Classificação:** diferença de contrato/robustez confirmada por leitura do fluxo. A ocorrência exige dados ou operações que causem erro no meio da execução; não foi reproduzida em teste.

**Teste necessário:** construir uma cena em que um contato inicial válido seja processado antes de um estado inválido ou overflow posterior e verificar se a chamada deixa o mundo parcialmente modificado. Depois decidir se a atomicidade é requisito do motor. Para simulação em produção, rollback ou cálculo em buffers temporários pode ser desejável.

### 13.3 Os campos públicos de Agent enfraquecem as validações dos construtores

Os construtores validam posição, velocidade, raio e massa inversa, mas `Agent` expõe todos esses campos como públicos. `World::new` também aceita agentes sem revalidação, e `agents_mut` permite mutação irrestrita.

Assim, valores NaN, infinitos, raios negativos ou massas inversas negativas podem entrar no mundo depois da construção. A integração só valida posição e velocidade; detectores e solvers não fazem uma validação global equivalente antes de usar os demais campos.

**Conclusão:** a validação de `Agent::try_new` é uma validação de entrada, não uma garantia contínua de invariantes do mundo.

**Decisão arquitetural pendente:** manter API mutável com precondição explícita e validação por etapa, ou encapsular campos e oferecer setters validados.

### 13.4 ImpulseSolver é um solver sequencial de uma passagem

O solver detecta a lista de contatos uma vez e aplica os impulsos sequencialmente, atualizando as velocidades imediatamente. Em cenas com múltiplos contatos, o impulso aplicado a um par altera a velocidade usada nos pares seguintes.

Isso é uma forma de resolução sequencial de contatos, mas atualmente:
- não há iterações configuráveis;
- não há redetecção durante a chamada;
- não há warm starting;
- a ordem dos pares pode afetar a solução de redes de contato;
- não há correção posicional de penetração.

**Conclusão:** o solver é adequado como implementação simples para colisões isoladas, mas ainda não está validado para pilhas, clusters ou muitos contatos simultâneos. Não devemos assumir que uma passagem seja suficiente para o jogo.

### 13.5 Centro coincidente no ImpulseSolver

Para distância zero, o impulso usa normal fixa `(1, 0)`. A correção posicional também usa essa normal, mas no shader experimental há uma política diferente para distâncias até `1e-6`.

Em centros coincidentes, a normal não é determinada geometricamente. O eixo fixo é uma convenção determinística, não uma solução física única. Em pares múltiplos coincidentes, a sequência e os índices podem determinar o padrão de separação.

### 13.6 Semântica de estatísticas

`SolverStats.corrections_applied` também é incrementado pelo `ImpulseSolver` quando um impulso de velocidade é aplicado. O nome pode induzir a leitura de que houve correção posicional, embora isso não aconteça.

Não é um erro numérico, mas recomenda-se considerar um nome/contador mais geral, como `contacts_resolved`, ou estatísticas separadas para correções posicionais e impulsos.

---

## 14. Lacunas de testes identificadas nesta etapa

- [ ] Detector customizado retornando `a == b`, `a > b` ou índice fora dos limites.
- [ ] Verificar comportamento do mundo após erro no meio de uma chamada de solver.
- [ ] Testar agentes mutados para NaN/Inf/raio negativo/massa inversa negativa.
- [ ] ImpulseSolver com três ou mais corpos em cadeia e em cluster.
- [ ] Reverter a ordem dos contatos no ImpulseSolver e medir a diferença.
- [ ] ImpulseSolver com massas diferentes e estáticos, medindo momento linear.
- [ ] ImpulseSolver com restituição 0 e 1, sem atrito, medindo energia cinética.
- [ ] ImpulseSolver com atrito, medindo dissipação de energia e impulso tangencial.
- [ ] Contatos simultâneos em cenas densas com mais de uma passagem/iteração.

## 15. Estado atualizado da auditoria

A inspeção estática já identificou fragilidades concretas de contrato de API e robustez, além das hipóteses numéricas anteriores. Ainda não foi executada uma bateria independente de testes matemáticos nesta etapa; portanto, nenhuma destas observações deve ser confundida com prova de que o solver falha nos cenários normais do benchmark.

**Prioridade técnica imediata:** construir o pequeno oráculo independente e testes analíticos para dois corpos; em paralelo, testar a ordem e convergência dos solvers em três ou mais corpos. Isso fornece uma base objetiva antes de mexer no algoritmo GPU.


## 16. Demonstração numérica concreta da divergência detector f32 / solver f64

Foi feita uma busca numérica sobre valores representáveis em `f32`, avaliando o mesmo par com:
1. a sequência de operações do detector (`f32`);
2. os valores `f32` convertidos para `f64`, como faz o solver posicional.

Foram encontrados exemplos nas duas direções. Os números abaixo são os valores efetivamente representáveis em `f32`, exibidos com casas suficientes.

### 16.1 Detector omite uma penetração que o solver reconheceria

Entradas:
- `radius_a = 0.005878953728824854`
- `radius_b = 1.244760274887085`
- `dx = 1.2430145740509033`
- `dy = -0.13788843154907227`

Resultado:
- Detector `f32`: `distance_squared == radius_sum_squared` após arredondamento, portanto não retorna contato (predicado estrito `<`).
- Solver `f64`: distância aproximada `1.2506392169039047`; soma dos raios `1.2506392286159098`; penetração aproximada `1.1712e-8`.

**Efeito:** o detector não entrega ao solver um par que o cálculo em `f64` classificaria como ligeiramente penetrante.

### 16.2 Detector inclui um contato que o solver descartaria

Entradas:
- `radius_a = 0.010549654`
- `radius_b = 0.057591625`
- `dx = -0.0018130922`
- `dy = -0.06811716`

Resultado:
- Detector `f32`: `distance_squared < radius_sum_squared`, portanto retorna contato.
- Solver `f64`: distância ao quadrado aproximada `0.004643234329800495`; soma dos raios ao quadrado aproximada `0.004643233877971061`; portanto não há penetração segundo a comparação do solver.

**Efeito:** o solver recebe o par, mas sua rotina posicional retorna sem aplicar correção.

### 16.3 Interpretação

A inconsistência não é apenas teórica: há entradas válidas em que as duas etapas classificam o mesmo par de formas opostas. As penetrações/separações desses exemplos são extremamente pequenas, então isso não demonstra impacto significativo na qualidade global da simulação. Demonstra, porém, que o contrato entre detector e solver não é matematicamente consistente na fronteira.

**Teste de regressão recomendado:** incorporar os dois casos como testes explícitos e, em seguida, decidir uma única regra de classificação para todo o pipeline. A escolha pode ser cálculo comum em `f32`, comum em `f64`, ou um predicado definido com tolerância; deve ser uma decisão explícita e testada, não uma alteração feita apenas para aproximar CPU e GPU.
