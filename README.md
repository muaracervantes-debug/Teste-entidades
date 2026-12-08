# Collision Lab

Laboratorio em Rust para comparar tecnicas de deteccao e resolucao de colisoes 2D entre agentes circulares.

## Objetivo

Medir desempenho e qualidade de diferentes tecnicas sob condicoes iniciais reproduziveis, com populacoes de ate 100.000 agentes.

## Estado do projeto

Em desenvolvimento. O primeiro marco estabelece o projeto Rust e o nucleo minimo da simulacao. Nenhum resultado de benchmark ou algoritmo de resolucao e considerado validado nesta etapa.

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

## Estrutura

- `core/`: agentes, mundo e estado da simulacao.
- `collision/`: deteccao, estruturas espaciais e solvers.
- `scenarios/`: geracao deterministica de cenarios.
- `metrics/`: metricas de desempenho e qualidade.
- `benchmark/`: execucao automatizada dos experimentos.
- `reporting/`: exportacao e comparacao de resultados.
- `rendering/`: visualizacao opcional.

## Principios metodologicos

1. Todos os algoritmos recebem copias do mesmo estado inicial.
2. Deteccao e resolucao sao componentes separados.
3. A avaliacao de qualidade deve ser independente do solver.
4. O benchmark headless nao depende de winit ou wgpu.
5. Variantes de iteracao do mesmo solver serao identificadas como configuracoes, nao como algoritmos independentes.
6. Nenhuma tecnica sera declarada vencedora sem atender aos criterios de qualidade.

## Licenca

MIT.
