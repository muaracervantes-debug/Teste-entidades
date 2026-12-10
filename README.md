# Collision Lab

Laboratorio em Rust para comparar tecnicas de deteccao e resolucao de colisoes 2D entre agentes circulares.

## Objetivo

Medir desempenho e qualidade de diferentes tecnicas sob condicoes iniciais reproduziveis, com populacoes de ate 100.000 agentes.

## Estado do projeto

- M1-M4: nucleo, geracao deterministica, detectores e solvers posicionais implementados.
- M5: tres cenarios estaticos reproduziveis implementados.
- M6: avaliacao independente da qualidade pos-resolucao, com tolerancia configuravel.
- M7 (primeira versao): benchmark headless reproduzivel, temporizacao separada e exportacao JSON.
- M8: estado dinamico dos agentes com velocidade inicial validada e integracao temporal explicita no mundo. `World::integrate(Timestep)` avanca agentes dinamicos, preserva estaticos e rejeita estados/resultados nao finitos sem atualizacao parcial.
- M9: solver baseado em impulsos com restituicao e atrito de Coulomb, validado pelo CI.
- M10: cenario dinamico deterministico `HeadOnCollision`, com duas fileiras de agentes em movimento oposto.
- M11: solver `RelaxedPbdSolver`, com relaxamento configuravel e testes de convergencia e determinismo.
- M12: auditoria do benchmark; amostras de deteccao e resolucao pareadas por repeticao, inclusao do RelaxedPBD e metodologia de percentis explicitada.
- Nenhuma tecnica foi declarada vencedora; resultados precisam ser coletados em execucao release no hardware-alvo.

## Requisitos e comandos

- Rust 1.87 ou superior.
- Windows como plataforma inicial de execucao e benchmark.
- Execucao headless como caminho padrao.

```powershell
cargo build --release
cargo test
cargo run --release
# Benchmark completo (1k, 10k, 50k e 100k agentes)
cargo run --release -- --benchmark
# Caminho de saida opcional
cargo run --release -- --benchmark resultados.json
```

### Iniciar benchmark no Windows

Basta dar dois cliques em `Benchmark-Overlap-Resolution.bat`, na pasta do projeto. O arquivo compila em modo release e executa o benchmark completo para 1.000, 10.000, 50.000 e 100.000 agentes. O resultado sera salvo como `benchmark-results.json` na mesma pasta. A janela permanece aberta ao final para mostrar o resultado ou eventuais erros.

Requisito: Rust 1.87 ou superior instalado e disponivel no PATH (`cargo`).

## Benchmarks separados por etapa

Cada etapa possui seu proprio arquivo de inicializacao:

- `Benchmark-Broadphase.bat`: estudo atual do SpatialHash; futuramente podera incluir outras tecnicas de broadphase.
- `Benchmark-Narrow-Phase.bat`: reservado; ainda sem benchmark configurado.
- `Benchmark-Overlap-Resolution.bat`: benchmark atual dos metodos de overlap resolution.
- `Benchmark-Local-Collision-Avoidance.bat`: reservado; ainda sem benchmark configurado.

Os arquivos reservados apenas identificam as etapas e nao executam testes.

## Estudo de alocacoes do SpatialHash

Para medir alocacoes sem adicionar custo ao benchmark principal, use `Benchmark-SpatialHash-Allocations.bat` ou execute:

```powershell
cargo run --release --bin spatial-hash-alloc-study -- spatial-hash-allocations.json
```

O estudo usa um alocador global instrumentado apenas no binario diagnostico, com `cell_size = 50`, os tres cenarios estaticos, quatro populacoes (1k, 10k, 50k e 100k), um aquecimento e cinco repeticoes por caso (12 casos). O relatorio separa alocacoes, realocacoes, desalocacoes, bytes solicitados/liberados e pico adicional de memoria viva. A geracao do mundo e a serializacao do JSON ficam fora da janela medida. O binario e isolado para que a instrumentacao nao altere a execucao do benchmark principal.

## Comparacao de armazenamento do SpatialHash

Para comparar o custo das estruturas internas sem alterar o detector de producao, execute `Benchmark-SpatialHash-Storage.bat` ou:

```powershell
cargo run --release --bin spatial_hash_storage_study -- spatial-hash-storage-study.json
```

A comparacao final testa tres capacidades iniciais do HashMap (`N/4`, `N/16` e `N/32`), mantendo os vetores por celula com crescimento normal. Usa `cell_size = 50`, os tres cenarios estaticos e cinco populacoes (1k, 10k, 50k, 100k e 200k), com um aquecimento e quinze repeticoes por estrategia (45 casos). A ordem das tres estrategias e rotacionada deterministicamente entre os casos para reduzir vieses de ordem. Cada resultado e validado contra os pares retornados pelo SpatialHashDetector atual. O JSON registra media, mediana, p90, minimo, maximo, as quinze amostras, contadores de alocacao da ultima repeticao e metricas de ocupacao. A comparacao final selecionou `N/16` para a implementacao de producao: apresentou o melhor compromisso agregado de tempo (especialmente mediana e p90) entre os tres candidatos, mantendo reducao relevante de bytes alocados em relacao a `N/4`. A capacidade foi aplicada em `SpatialHashDetector`; o estudo diagnostico nao altera automaticamente o detector.

## Deteccao de colisoes (M3)

- `CollisionDetector`: contrato comum de deteccao.
- `BruteForceDetector`: referencia O(n^2), com pares em ordem deterministica.
- `SpatialHashDetector`: insere o AABB completo de cada circulo em todas as celulas intersectadas. Cada par e testado somente na primeira celula compartilhada pelos AABBs; apenas os contatos verdadeiros sao ordenados ao final para manter determinismo.
- Tangencia exata nao e colisao: somente penetracao estritamente positiva e retornada.
- Coordenadas negativas usam arredondamento para baixo (`floor`); tamanho de celula deve ser finito e positivo.

A insercao do AABB completo evita depender de uma vizinhanca fixa de 3x3. O spatial hash e validado contra brute force em mundos pequenos e deterministas.


### Estudo de tamanho das celulas do SpatialHash

Para comparar a broadphase sem executar os solvers, rode `Benchmark-Broadphase.bat` ou o comando abaixo:

```powershell
cargo run --release -- --spatial-hash-study
```

O estudo gera `spatial-hash-study.json` com 144 casos (3 cenarios × 4 populacoes × 12 tamanhos de celula: 5, 10, 15, 20, 30, 40, 50, 60, 70, 80, 90 e 100). Cada caso usa um aquecimento e cinco repeticoes. O relatorio registra tempo medio, minimo, maximo, p50, p95, celulas ocupadas, insercoes totais, pares candidatos unicos, colisões confirmadas e ocupacao maxima. O campo `case_count` permite validar a quantidade de casos. A medicao inclui a instrumentacao dos contadores; compare os tamanhos de celula dentro do mesmo estudo e nao diretamente com os tempos do benchmark principal.

## Solvers (M4)

- `PositionalCorrectionSolver`: uma passagem sequencial sobre os contatos detectados no inicio.
- `JacobiPositionalCorrectionSolver`: quatro iteracoes no benchmark; acumula correcoes calculadas a partir do mesmo snapshot e aplica os deslocamentos simultaneamente. Se as correcoes de um agente se cancelarem exatamente, aplica a maior correcao individual, com desempate deterministico, para evitar que agentes internos fiquem congelados em grades simetricas.
- `PbdSolver`: refaz a deteccao a cada iteracao; o benchmark compara 1, 2 e 4 iteracoes.
- `NoCollision`: grupo de controle, sem executar deteccao nem resolucao dentro da janela cronometrada.
- `RelaxedPbdSolver`: PBD iterativo com fator de relaxamento configuravel em `(0, 1]`, limitando o deslocamento aplicado por contato em cada iteracao.
- Ambos distribuem o deslocamento conforme a massa inversa; agentes com massa inversa zero sao estaticos.
- Centros coincidentes usam direcao deterministica.
- `ImpulseSolver`: aplica impulso normal com coeficiente de restituicao configuravel e impulso tangencial limitado pelo atrito de Coulomb. Atua somente em contatos que se aproximam; nao corrige penetracao posicional.

## Cenarios (M5)

`ScenarioKind` fornece distribuicoes iniciais reproduziveis:

- `InitialOverlap`: grade compacta com sobreposicoes intencionais.
- `HighDensity`: agentes confinados a regiao central.
- `UniformDistribution`: distribuicao uniforme por todo o mundo.
- `HeadOnCollision`: agentes dinamicos em duas fileiras, deslocando-se um contra o outro; util para avaliar sequencias de contatos e resposta a impulsos.

`ScenarioConfig` compartilha populacao, limites, raio, massa inversa e seed. O cenario dinamico permite exercitar integracao temporal e o solver de impulsos em uma configuracao reproduzivel.

## Metricas e benchmark (M6-M7)

`evaluate_quality` e `evaluate_quality_with_tolerance` calculam, fora da janela cronometrada, quantidade de pares em colisao, pares nao resolvidos, penetracao media e maxima. A tolerancia e finita, nao negativa e configuravel.

O modulo `benchmark` fornece `BenchmarkConfig`, `run_benchmark` e estruturas serializaveis de resultado. O comando headless:

```powershell
cargo run --release -- --benchmark
cargo run --release -- --benchmark resultados.json
```

A configuracao padrao do comando executa uma matriz com tres cenarios estaticos (`InitialOverlap`, `HighDensity` e `UniformDistribution`), cada um com populacoes de 1.000, 10.000, 50.000 e 100.000 agentes, uma rodada de aquecimento e cinco repeticoes. A API `run_benchmark` continua permitindo executar um unico cenario selecionado em `BenchmarkConfig`. Cada repeticao de solver comeca de uma copia identica do estado inicial. A deteccao e cronometrada separadamente para cada solver e suas amostras sao pareadas por indice com as amostras de resolucao; o tempo de resolucao inclui as deteccoes internas realizadas pelo solver. Sao comparados o controle `NoCollision`, `PositionalCorrection`, `JacobiPositionalCorrection` com 4 iteracoes, `PBD` com 1, 2 e 4 iteracoes e `RelaxedPBD` (quatro iteracoes por padrao, relaxamento 0,65). `ImpulseSolver` nao faz parte desta comparacao posicional: sua avaliacao requer uma metodologia temporal com integracao e metricas de velocidade. O custo de avaliacao da qualidade fica fora das janelas cronometradas.

O comando padrao agrega os tres cenarios em um unico JSON (84 casos: 3 cenarios × 4 populacoes × 7 solvers). `HeadOnCollision` nao entra nesta matriz: ele representa um experimento dinamico que exige integracao temporal e metricas de velocidade, e nao deve ser tratado como um caso posicional estatico. O JSON registra amostras, media, p50, p95, p99, minimo, maximo. Percentis usam o indice `ceil((n - 1) * p)` sobre amostras ordenadas; com cinco amostras, p95 e p99 correspondem ao maximo. pares detectados e nao resolvidos, penetracao media/maxima e taxa equivalente de processamento (`1000 / tempo_ms`). Essa taxa nao e FPS de renderizacao. A memoria reporta a estimativa do armazenamento contiguo dos agentes (`size_of::<Agent>() * quantidade`) e snapshots do RSS real atual e de pico do processo, em bytes, quando suportados pelo sistema operacional (Windows via GetProcessMemoryInfo e Linux via /proc/self/status). Em outras plataformas sem implementacao, os campos RSS ficam null. A qualidade registra `collision_pairs` (pares sobrepostos no estado inicial), `remaining_overlaps` (pares sobrepostos no estado final), `resolved_initial_pairs` (pares iniciais que deixaram de se sobrepor), `persistent_initial_pairs` (pares iniciais que continuam sobrepostos), `newly_created_pairs` (pares finais que nao existiam inicialmente), `unresolved_pairs` (sobreposicoes finais com penetracao acima da tolerancia), `overlapping_agents` (agentes distintos envolvidos no estado final), alem da penetracao media e maxima finais. Assim, `resolved_initial_pairs + persistent_initial_pairs = collision_pairs` e `persistent_initial_pairs + newly_created_pairs = remaining_overlaps`. O formato do JSON passa a `format_version: 7` para registrar essas metricas de transicao, alem de `solver_iterations` e `relaxation_factor`. Esses campos permitem auditar a configuracao efetiva: `RelaxedPBD` usa os valores de `pbd_iterations` e `relaxation` da configuracao recebida (quatro iteracoes e relaxamento 0,65 por padrao). `PBD_1` e `PositionalCorrection` executam a mesma passagem de correcoes sobre a mesma lista inicial de contatos; portanto, sao controles de implementacao equivalentes, nao metodos matematicamente distintos. `detection` e uma medicao diagnostica isolada; `resolution` e `total_collision_processing` representam o tempo de parede do solver, que ja inclui suas deteccoes internas, sem somar novamente a deteccao isolada.

A versao atual mede Spatial Hash com NoCollision, Positional Correction, Jacobi Positional Correction (4), PBD (1/2/4), RelaxedPBD, em execucao single-thread. Brute force permanece como referencia de validacao em populacoes pequenas; nao e executado automaticamente para 100 mil agentes devido ao custo O(n²). Para resultados comparaveis, executar em build release, na mesma maquina e sem carga concorrente significativa.

## Principios metodologicos

1. Todos os algoritmos recebem copias do mesmo estado inicial.
2. Deteccao e resolucao sao componentes separados.
3. A avaliacao de qualidade e independente do solver.
4. O benchmark headless nao depende de renderizacao.
5. Variantes de iteracao do mesmo solver sao configuracoes, nao algoritmos independentes.
6. Nenhuma tecnica sera declarada vencedora sem atender aos criterios de qualidade.

## Estrutura

- `core/`: agentes, mundo, geracao deterministica, timestep e integracao temporal.
- `collision/`: detectores, pares e solvers.
- `scenarios.rs`: cenarios experimentais.
- `metrics.rs`: avaliacao independente de qualidade.
- `benchmark/`, `reporting/`, `rendering/`: etapas futuras.

## Licenca

MIT.
