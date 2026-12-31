<div align="center">

<a href="https://bioterioforte.com.br">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="img/readme/banner-escuro.jpg">
    <img src="img/readme/banner-claro.jpg" alt="Biotério Forte: tampa-moradia inteligente que acompanha roedores de laboratório sem abrir a caixa" width="100%">
  </picture>
</a>

<br><br>

[![Site](https://img.shields.io/badge/site-bioterioforte.com.br-2f6fe4?style=flat-square)](https://bioterioforte.com.br)
[![Pesquisa Aberta - Open Health](https://img.shields.io/badge/Pesquisa_Aberta-Open_Health-14804f?style=flat-square)](downloads/TERMO-DE-USO.txt)
![Estágio: protótipo em validação](https://img.shields.io/badge/est%C3%A1gio-prot%C3%B3tipo_em_valida%C3%A7%C3%A3o-b4540a?style=flat-square)
[![Uso: somente pesquisa](https://img.shields.io/badge/uso-somente_pesquisa-0e2238?style=flat-square)](#termo-de-uso)

**[Ver o site](https://bioterioforte.com.br)** &nbsp;·&nbsp;
**[Testar a demo de IA](https://bioterioforte.com.br/demo/)** &nbsp;·&nbsp;
**[Baixar o material](#downloads)** &nbsp;·&nbsp;
**[Falar com a equipe](mailto:founder@thotiacorp.com.br)**

</div>

<br>

O Biotério Forte é uma tampa que se encaixa na caixa-moradia que o biotério já usa. Ela mede temperatura, comportamento, ambiente e alimentação dos animais de forma contínua, para que o pesquisador acompanhe o experimento sem abrir a caixa nem depender de anotação na prancheta.

Este repositório reúne o site, a demonstração de IA e todo o material para montar e usar o equipamento.

## O que ele mede

| | Grupo | O que é registrado |
| :---: | --- | --- |
| 🌡️ | **Termografia** | Temperatura do animal pela câmera térmica, sem contato |
| 🐀 | **Comportamento** | Deslocamento, imobilidade e interação entre os animais |
| 💧 | **Ambiente** | Luz, som, temperatura e umidade dentro da caixa |
| ⚖️ | **Dieta** | Consumo de ração e de água, por células de carga |

## Como funciona

```mermaid
flowchart LR
  S["Sensores da caixa"] --> N["Arduino Nano"]
  N --> E["ESP32-CAM<br/>back-end"]
  P["Células de carga"] --> E
  E -->|"Wi-Fi"| F["Painel no navegador<br/>front-end"]
  V["Vídeo da caixa"] --> A["API de IA<br/>Python"]
  A --> D["Página de demonstração"]
```

- **Equipamento:** o ESP32-CAM recebe as leituras, guarda as mais recentes e as envia pela rede. Não precisa de servidor.
- **Análise por IA:** uma API separada segmenta os animais no vídeo e calcula trajetória, comportamentos e contato. Roda no computador do pesquisador.

## Resultados até aqui

<table>
  <tr>
    <td width="33%"><img src="img/readme/estrutura.jpg" alt="Mapa de tensão do protetor da placa"></td>
    <td width="33%"><img src="img/readme/ventilacao.jpg" alt="Linhas de corrente do ar dentro da caixa"></td>
    <td width="33%"><img src="img/readme/ia.jpg" alt="Quadro térmico de exemplo com dois animais"></td>
  </tr>
  <tr>
    <td valign="top"><b>Estrutura</b><br>27 peças e 56 casos de carga simulados. Em 46 deles, o coeficiente de segurança é de 2 ou mais.</td>
    <td valign="top"><b>Ventilação</b><br>O ar entra pela lateral, circula na caixa e sai pela sobretampa HEPA.</td>
    <td valign="top"><b>IA</b><br>Segmentação e comportamento de roedores em vídeo. A imagem é um exemplo ilustrativo.</td>
  </tr>
</table>

> [!IMPORTANT]
> O Biotério Forte é um **protótipo em validação** e não é um produto certificado. Os resultados acima vêm de simulação e de bases públicas de vídeo, e os programas foram testados em emulador, sem a placa física. Ainda falta o ensaio com animais.

## Downloads

<table>
  <tr>
    <td width="130" align="center"><a href="downloads/manuais/manual-usuario.pdf"><img src="img/readme/capa-usuario.jpg" width="110" alt="Capa do Manual do Usuário"></a></td>
    <td><b><a href="downloads/manuais/manual-usuario.pdf">Manual do Usuário</a></b><br>Para quem usa o equipamento na rotina do biotério.</td>
    <td width="130" align="center"><a href="downloads/manuais/manual-tecnico.pdf"><img src="img/readme/capa-tecnico.jpg" width="110" alt="Capa do Manual Técnico"></a></td>
    <td><b><a href="downloads/manuais/manual-tecnico.pdf">Manual Técnico</a></b><br>Para quem monta, instala e faz a manutenção.</td>
  </tr>
</table>

| Pacote | O que vem dentro |
| --- | --- |
| [**Firmware da placa**](downloads/software/firmware-placa.zip) | Programas do Arduino Nano e do ESP32-CAM, compilados e com o código |
| [**Back-end**](downloads/software/sistema-backend.zip) | Código do ESP32-CAM e descrição da API |
| [**Front-end**](downloads/software/sistema-frontend.zip) | Painel pronto para abrir no navegador e código em React |
| [**3D, impressoras pequenas**](downloads/3d/impressoras-pequenas.zip) | Carenagem dividida em 9 mesas de impressão e demais peças |
| [**3D, impressoras grandes ou injetoras**](downloads/3d/impressoras-grandes-injetoras.zip) | Peças inteiras em STL |

> [!WARNING]
> Antes de ligar a placa, faça as conferências do Manual Técnico. E troque a senha de Wi-Fi de fábrica, que é pública.

## Rodar no seu computador

**Só o site**

```bash
git clone https://github.com/THOTIACORP/bioterio.git
cd bioterio
python -m http.server 8000
```

Abra <http://localhost:8000>. Não há etapa de build.

**Site com a análise por IA:** siga o [guia da API](api/README.md). O modelo treinado não está no repositório por causa do tamanho. Sem ele, a página da demo mostra um resultado de exemplo.

## O que há em cada pasta

```text
bioterio/
├── index.html      site inteiro em um arquivo, com os modelos 3D embutidos
├── demo/           página da demonstração de IA
├── api/            API de análise de vídeo (FastAPI)
├── downloads/      manuais, software, arquivos 3D e termo de uso
├── modelos/        modelo 3D ilustrativo da placa (STL)
├── noticias/       páginas de notícias
├── sim/            imagens das simulações
├── img/            fotos e imagens do site e deste README
└── equipe/         fotos da equipe
```

<details>
<summary><b>Manutenção do site</b></summary>

<br>

- **Publicação:** o GitHub Pages publica a branch `main`. O domínio fica no arquivo `CNAME`.
- **Trocar um arquivo para baixar:** mantenha o mesmo nome e atualize a data no card. Os detalhes estão em [`downloads/LEIA-ME.md`](downloads/LEIA-ME.md).
- **Imagem ao compartilhar o link:** é a `og-v2.jpg` (1200 × 630). As tags ficam no `<head>` do `index.html`.
- **Ícones:** `favicon.ico`, `favicon-32.png`, `icon-192.png`, `icon-512.png` e `apple-touch-icon.png`.
- **Internet:** as fontes, o Bootstrap e o Chart.js vêm de CDN. Sem conexão, a página abre com a aparência simplificada.
- **3D:** usa WebGL e precisa de um navegador atual.

</details>

## Equipe

<table>
  <tr>
    <td align="center" width="25%"><img src="equipe/ronnei.jpg" width="90" height="90" alt=""><br><b>Ronnei Borges</b><br><sub>Idealizador e pesquisador</sub></td>
    <td align="center" width="25%"><img src="equipe/rafael.jpg" width="90" height="90" alt=""><br><b>Rafael Guerra Lund</b><br><sub>Orientador</sub></td>
    <td align="center" width="25%"><img src="equipe/flavia.jpg" width="90" height="90" alt=""><br><b>Flávia Ferrari</b><br><sub>Engenharia civil, estrutura</sub></td>
    <td align="center" width="25%"><img src="equipe/jhonatas.jpg" width="90" height="90" alt=""><br><b>Jhonatas Valério</b><br><sub>Mecatrônica, eletrônica</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="equipe/leonardo.jpg" width="90" height="90" alt=""><br><b>Leonardo Rodrigues</b><br><sub>Engenharia de software</sub></td>
    <td align="center"><img src="equipe/lucas.jpg" width="90" height="90" alt=""><br><b>Lucas Kriesel Sperotto</b><br><sub>Colaborador, impressão 3D</sub></td>
    <td align="center"><img src="equipe/paulo.jpg" width="90" height="90" alt=""><br><b>Paulo Henderson</b><br><sub>Demonstração em eventos</sub></td>
    <td></td>
  </tr>
</table>

## Termo de uso

O material é **aberto somente para pesquisa**. Você pode baixar, usar, reproduzir e modificar em pesquisa científica. Qualquer outro uso, inclusive comercial, depende de autorização. Leia o [termo completo](downloads/TERMO-DE-USO.txt).

Para pedir autorização ou propor uma parceria, escreva para [founder@thotiacorp.com.br](mailto:founder@thotiacorp.com.br).

---

<div align="center">

<sub>Projeto de mestrado do PPG em Ciência e Engenharia de Materiais da UFPel, com apoio de CNPq, FINEP e FAPEMAT, pelos programas Centelha MT e InovaMT.</sub>

<sub>© 2026 Ronnei Borges Peres</sub>

</div>
