# Arquivos da seção Downloads

Coloque cada arquivo na pasta indicada, com exatamente este nome, e publique o site.
O botão correspondente muda sozinho de "Em breve" para o download, com o tamanho do arquivo.

| Card | Arquivo |
| --- | --- |
| Manual do técnico | `downloads/manuais/manual-tecnico.pdf` |
| Manual do usuário | `downloads/manuais/manual-usuario.pdf` |
| Firmware da placa | `downloads/software/firmware-placa.zip` |
| Sistema, back-end | `downloads/software/sistema-backend.zip` |
| Sistema, front-end | `downloads/software/sistema-frontend.zip` |
| 3D, impressoras pequenas | `downloads/3d/impressoras-pequenas.zip` |
| 3D, impressoras grandes ou injetoras | `downloads/3d/impressoras-grandes-injetoras.zip` |

- Para usar outro nome ou outra extensão, mude o `data-file` do botão no `index.html`.
- Ao trocar um arquivo, atualize também a data "Atualizado em" do card no `index.html` (nos dois lugares: `datetime` e o texto).
- O GitHub recusa arquivos com mais de 100 MB.
- Abrindo o `index.html` com duplo clique, os botões ficam sempre em "Em breve". Para testar, use `python -m http.server 8000` e abra http://localhost:8000.
- Antes de publicar firmware e sistema, retire senhas de Wi-Fi, chaves e arquivos `.env`.
