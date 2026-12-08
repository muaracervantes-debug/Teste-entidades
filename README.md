# Collision Lab

Laboratorio em Rust para comparar tecnicas de deteccao e resolucao de colisoes 2D entre agentes circulares.

## Objetivo

Medir desempenho e qualidade de diferentes tecnicas sob condicoes iniciais reproduziveis, com populacoes de ate 100.000 agentes.

## Estado do projeto

M5 iniciado: cenarios estaticos reproduziveis de sobreposicao inicial, alta densidade e distribuicao uniforme. M4 concluido no codigo (correcao posicional e PBD); M3 concluido no codigo (detectores brute force e spatial hash); M2 concluido no codigo. O CI Windows valida formatacao, testes headless e compilacao da feature desktop. Nenhum resultado de benchmark esta validado.

## Requisitos

- Rust 1.87 ou superior.
- Windows como plataforma inicial de execucao e benchmark.
- Execucao headless como caminho padrao.
- A feature `desktop` sera reservada para janela e renderizacao com winit/wgpu.

## Compilar e testar

```powershell
cargo build --release
cargo test
cargo run --release
```

## Deteccao de colisoes (M3)

- `CollisionDetector`: contrato comum de deteccao.
- `BruteForceDetector`: referencia O(n^2), com pares em ordem deterministica.
- `SpatialHashDetector`: insere o AABB completo de cada circulo em todas as celulas intersectadas, deduplica pares e aplica o teste circular exato.
- `CollisionPair`: indices normalizados e sem auto-pares.
- Tangencia exata nao e colisao: somente penetracao estritamente positiva e retornada.
- Coordenadas negativas usam arredondamento para baixo (`floor`); tamanho de celula deve ser finito e positivo.
- Testes cobrem raios variados, coordenadas negativas, tamanhos de celula distintos e comparacao com brute force em mundos gerados deterministicamente.

A insercao do AABB completo evita depender de uma vizinhanca fixa de 3x3 e mantem a garantia de nao omitir pares sobrepostos. O Spatial Hash pode gerar candidatos repetidos em varias celulas; a ordenacao e deduplicacao remove essas repeticoes antes da filtragem exata.

## Solvers de colisao (M4)

- `CollisionSolver`: interface de resolucao independente do detector concreto.
- `PositionalCorrectionSolver`: uma passagem; detecta os contatos no inicio e os processa em ordem deterministica, recalculando a penetracao antes de cada correcao.
- `PbdSolver`: Position Based Dynamics com numero de iteracoes configuravel; refaz a deteccao a cada iteracao.
- Ambos distribuem o deslocamento conforme a massa inversa. Agentes estaticos (`inverse_mass = 0`) nao se movem.
- Centros coincidentes usam uma direcao deterministica de desempate.
- Calculos geometricos e de correcao usam intermediarios f64 para reduzir erros numericos; posicoes invalidas geram erro.
- As estatisticas do solver registram iteracoes, contatos processados e correcoes aplicadas. O custo de avaliacao de qualidade fica fora dessas estatisticas.

PBD e uma familia de resolucao posicional baseada em restricoes. Variar o numero de iteracoes e uma configuracao do mesmo solver, nao um algoritmo independente. O solver de impulsos (velocidades), que pode ser avaliado como uma tecnica distinta sob a designacao HardBody apos definicao formal, ainda nao foi implementado.

## Cenarios experimentais (M5)\n\n`ScenarioKind` oferece tres distribuicoes iniciais reproduziveis: `InitialOverlap` (grade compacta com contatos intencionais), `HighDensity` (agentes confinados a regiao central de metade da largura e altura do mundo) e `UniformDistribution` (distribuicao uniforme por todo o mundo). `ScenarioConfig` compartilha populacao, limites, raio, massa inversa e seed. Cenarios dinamicos de pressao de contato e gargalo ficam para uma etapa posterior, pois exigem velocidade e dinamica temporal, ainda ausentes do modelo de agente.\n\n## Nucleo implementado

- `Agent::try_new`: valida posicao, raio e massa inversa.
- `World::snapshot`: clona o estado para experimentos isolados.
- `World::uniform`: gera populacao uniforme com seed explicita usando ChaCha8.
- `WorldBounds`: define os limites do mundo e impede que os circulos gerados ultrapassem as bordas.
- `Timestep`: intervalo fixo em segundos; padrao de 1/60 s.

A geracao uniforme permite sobreposicoes entre agentes intencionalmente. Isso e necessario para cenarios que testam deteccao e resolucao. A mesma seed e a mesma configuracao produzem exatamente o mesmo estado inicial.

## Estrutura

- `core/`: agentes, mundo, geracao deterministica e timestep.
- `collision/`: detectores, pares de contato e solvers posicionais.
- `scenarios`: geracao deterministica dos cenarios estaticos de M5.
- `metrics/`: metricas de desempenho e qualidade (a implementar).
- `benchmark/`: execucao automatizada (a implementar).
- `reporting/`: exportacao e comparacao de resultados (a implementar).
- `rendering/`: visualizacao opcional (a implementar).

## Principios metodologicos

1. Todos os algoritmos recebem copias do mesmo estado inicial.
2. Deteccao e resolucao sao componentes separados.
3. A avaliacao de qualidade deve ser independente do solver.
4. O benchmark headless nao depende de winit ou wgpu.
5. Variantes de iteracao do mesmo solver serao identificadas como configuracoes, nao como algoritmos independentes.
6. Nenhuma tecnica sera declarada vencedora sem atender aos criterios de qualidade.

## Licenca

MIT.
