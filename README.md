# Collision Lab

Laboratorio em Rust para comparar tecnicas de deteccao e resolucao de colisoes 2D entre agentes circulares.

## Objetivo

Medir desempenho e qualidade de diferentes tecnicas sob condicoes iniciais reproduziveis, com populacoes de ate 100.000 agentes.

## Estado do projeto

M3 concluido no codigo (detectores brute force e spatial hash); M2 concluido no codigo: estrutura Rust, modelo de agente validado, timestep fixo e geracao uniforme deterministica de mundos. A compilacao e os testes ainda precisam ser executados em ambiente Windows com Rust instalado. Os testes de deteccao foram escritos para comparar o Spatial Hash com brute force, mas ainda precisam ser executados em Windows. Nenhum resultado de benchmark esta validado.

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

## Nucleo implementado

- `Agent::try_new`: valida posicao, raio e massa inversa.
- `World::snapshot`: clona o estado para experimentos isolados.
- `World::uniform`: gera populacao uniforme com seed explicita usando ChaCha8.
- `WorldBounds`: define os limites do mundo e impede que os circulos gerados ultrapassem as bordas.
- `Timestep`: intervalo fixo em segundos; padrao de 1/60 s.

A geracao uniforme permite sobreposicoes entre agentes intencionalmente. Isso e necessario para cenarios que testam deteccao e resolucao. A mesma seed e a mesma configuracao produzem exatamente o mesmo estado inicial.

## Estrutura

- `core/`: agentes, mundo, geracao deterministica e timestep.
- `collision/`: interface de deteccao, detector brute force de referencia e Spatial Hash com filtragem circular exata.
- `scenarios/`: cenarios experimentais (a implementar).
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
