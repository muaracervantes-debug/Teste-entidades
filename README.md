# Collision Lab

Laboratorio em Rust para comparar tecnicas de deteccao e resolucao de colisoes 2D entre agentes circulares.

## Objetivo

Medir desempenho e qualidade de diferentes tecnicas sob condicoes iniciais reproduziveis, com populacoes de ate 100.000 agentes.

## Estado do projeto

- M1-M4: nucleo, geracao deterministica, detectores e solvers posicionais implementados.
- M5: tres cenarios estaticos reproduziveis implementados.
- M6 (parcial): avaliacao independente da qualidade pos-resolucao implementada.
- Benchmark automatizado, dinamica temporal e relatorios ainda nao implementados.
- Nenhuma tecnica foi declarada vencedora; nao ha resultados de benchmark validados.

## Requisitos e comandos

- Rust 1.87 ou superior.
- Windows como plataforma inicial de execucao e benchmark.
- Execucao headless como caminho padrao.

```powershell
cargo build --release
cargo test
cargo run --release
```

## Deteccao de colisoes (M3)

- `CollisionDetector`: contrato comum de deteccao.
- `BruteForceDetector`: referencia O(n^2), com pares em ordem deterministica.
- `SpatialHashDetector`: insere o AABB completo de cada circulo em todas as celulas intersectadas, deduplica pares e aplica o teste circular exato.
- Tangencia exata nao e colisao: somente penetracao estritamente positiva e retornada.
- Coordenadas negativas usam arredondamento para baixo (`floor`); tamanho de celula deve ser finito e positivo.

A insercao do AABB completo evita depender de uma vizinhanca fixa de 3x3. O spatial hash e validado contra brute force em mundos pequenos e deterministas.

## Solvers (M4)

- `PositionalCorrectionSolver`: uma passagem sobre os contatos detectados no inicio.
- `PbdSolver`: refaz a deteccao a cada iteracao.
- Ambos distribuem o deslocamento conforme a massa inversa; agentes com massa inversa zero sao estaticos.
- Centros coincidentes usam direcao deterministica.
- O solver de impulsos baseado em velocidades ainda nao foi implementado.

## Cenarios (M5)

`ScenarioKind` fornece tres distribuicoes iniciais reproduziveis:

- `InitialOverlap`: grade compacta com sobreposicoes intencionais.
- `HighDensity`: agentes confinados a regiao central.
- `UniformDistribution`: distribuicao uniforme por todo o mundo.

`ScenarioConfig` compartilha populacao, limites, raio, massa inversa e seed. Pressao de contato e gargalo dinamicos exigem velocidade e dinamica temporal, ainda ausentes do modelo.

## Metricas (M6 — parcial)

`evaluate_quality` calcula, fora da janela cronometrada do solver:

- quantidade de pares em colisao;
- quantidade de pares nao resolvidos (igual a quantidade de pares retornados pelo detector);
- penetracao media;
- penetracao maxima.

A funcao recebe um detector independente. Use spatial hash para avaliar populacoes grandes e mantenha brute force como referencia em populacoes pequenas. O custo da avaliacao nao deve ser somado ao tempo do solver. Medicao de tempo, memoria, percentis e execucao automatizada pertencem a etapa de benchmark, ainda pendente.

## Principios metodologicos

1. Todos os algoritmos recebem copias do mesmo estado inicial.
2. Deteccao e resolucao sao componentes separados.
3. A avaliacao de qualidade e independente do solver.
4. O benchmark headless nao depende de renderizacao.
5. Variantes de iteracao do mesmo solver sao configuracoes, nao algoritmos independentes.
6. Nenhuma tecnica sera declarada vencedora sem atender aos criterios de qualidade.

## Estrutura

- `core/`: agentes, mundo, geracao deterministica e timestep.
- `collision/`: detectores, pares e solvers.
- `scenarios.rs`: cenarios experimentais.
- `metrics.rs`: avaliacao independente de qualidade.
- `benchmark/`, `reporting/`, `rendering/`: etapas futuras.

## Licenca

MIT.
