# Classificação de Galáxias com DenseNet121 e Fine-Tuning

## Equipe
- Gustavo Pukanski Schatzmann

## Links

- **Notebook:** https://colab.research.google.com/drive/1hhA4fmLGbcAtmiPsXNvP0t34jD2rp8c3?usp=sharing
- **Dataset Utilizado (Galaxy10 DECaLS):** https://zenodo.org/records/10845026
- **Repositório:** https://github.com/pukanski/ProcessamentoDeImagens
- **Vídeo da Apresentação**: https://drive.google.com/file/d/1SCgzvBgPtUNdV3bTzMryjjNe4SzJvSsS/view?usp=sharing

## Abordagem
O projeto usa redes neurais convolucionais (CNNs) com transfer learning, fine-tuning em duas fases e test-time augmentation (TTA) pra classificar imagens astronômicas de galáxias em 10 classes morfológicas distintas.

- **Modelo base:** DenseNet121 pré-treinada na ImageNet (sem a camada de classificação original, com include_top=False).
- **Adaptações:** Adição de globalAveragePooling2D, batchNormalization, dropout (0.4), dense, dropout (0.3) e camada de saída dense. Também foi feito data augmentation no treinamento com espelhamento horizontal, espelhamento vertical e rotação.
- **Estratégia de treinamento:** Divisão 70% treino, 15% validação e 15% teste. Na Fase 1, apenas as novas camadas superiores foram treinadas com uma taxa de aprendizado de 1e-3. Na Fase 2 de fine-tuning, toda a rede foi descongelada e ajustada com taxa de aprendizado inicial de 1e-4, earlyStopping e reduceLROnPlateau.
- **Estratégia de avaliação:** Aplicação de test-time augmentation (TTA) no conjunto de teste com 4 transformações geométricas por imagem.

## Resumo dos Resultados (Conjunto de Teste — 2.661 imagens)

| Versão do Modelo | Estratégia | Acurácia | Precisão (Pond.) | Recall (Pond.) | F1-Score (Pond.) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1ª Versão** | Fine-Tuning parcial | **65,92%** | **66,06%** | **65,92%** | **64,66%** |
| **2ª Versão** | Fine-Tuning completo | **86,32%** | **85,83%** | **86,32%** | **85,90%** |
| **3ª Versão** | Fine-Tuning completo + TTA | **87,30%** | **86,75%** | **87,30%** | **86,86%** |

#### Matriz de Confusão da 3ª Versão
![Matriz de Confusão](Imagens/matriz-de-confusao.png)

#### Gráficos de Treinamento da 3ª Versão
![Gráficos de Treinamento](Imagens/graficos.png)


## Instruções de Uso
1. Abra o arquivo do notebook (.ipynb) no Google Colab.
2. Ative a aceleração por hardware em **Ambiente de execução -> Alterar o tipo de ambiente de execução -> GPU T4**.
3. Na **Célula 1**, autorize o acesso ao drive (ele vai criar a pasta Projeto_Galaxias_CNN no drive pra salvar o modelo e o histórico).

### Opção A — Executar o treinamento completo do zero
1. Execute sequencialmente as **Células 1 a 7** (o download do dataset é automático e, no final da fase 2, o melhor modelo e o histórico vão ser salvos no drive).
2. Execute a **Célula 8** (opcional) e, depois as **Células 9 e 10** para gerar os gráficos de evolução, o relatório de classificação com TTA e a matriz de confusão.

### Opção B — Apenas carregar o modelo já treinado (sem retreinar)
1. Ver se os arquivos densenet121_galaxias.keras e historico_treino.json estão na pasta MyDrive/Projeto_Galaxias_CNN do seu drive.
2. Execute as **Células 1, 2, 3 e 4** (preparação do ambiente, download do dataset e divisão treino/validação/teste com a mesma SEED = 159).
3. **Pule as Células 5, 6 e 7** (construção e treinamento).
4. Execute as **Células 8, 9 e 10** para carregar o modelo salvo, exibir os gráficos e rodar a avaliação final com TTA.

# Evolução do Projeto

## Primeira Versão

### O que foi feito e por quê
Na primeira tentativa, a ideia foi mexer o mínimo possível na rede que já veio pronta. Deixei quase toda a rede travada, liberando apenas as últimas camadas para aprender, com um ritmo de aprendizado bem lento e poucas rodadas de treino.

**O que aconteceu:** Como a rede original foi ensinada com fotos comuns do dia a dia, mexer tão pouco nela não foi suficiente para que ela se adaptasse bem as fotos de galáxias. Por isso, o acerto ficou limitado em 65,92%.

### Resultados
**Acurácia:** 65.92%

| Classe | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| 0: Perturbadas | 0.5000 | 0.1790 | 0.2636 | 162 |
| 1: Em Fusão | 0.6185 | 0.6007 | 0.6095 | 278 |
| 2: Suaves Redondas | 0.6121 | 0.9144 | 0.7333 | 397 |
| 3: Suaves Intermediárias | 0.7811 | 0.5987 | 0.6778 | 304 |
| 4: Suaves Alongadas | 0.6471 | 0.4400 | 0.5238 | 50 |
| 5: Espirais Barradas | 0.6888 | 0.5407 | 0.6058 | 307 |
| 6: Espirais Sem Barra (Fechadas) | 0.5526 | 0.6691 | 0.6053 | 275 |
| 7: Espirais Sem Barra (Abertas) | 0.5781 | 0.5355 | 0.5560 | 394 |
| 8: De Perfil (Sem Bojo) | 0.8762 | 0.8310 | 0.8530 | 213 |
| 9: De Perfil (Com Bojo) | 0.7620 | 0.9004 | 0.8254 | 281 |
| **Accuracy** | | | **0.6592** | **2661** |
| **Macro Avg** | **0.6617** | **0.6209** | **0.6254** | **2661** |
| **Weighted Avg** | **0.6606** | **0.6592** | **0.6466** | **2661** |

### Código da fase 2 da primeira versão
```python
base_model.trainable = True
for layer in base_model.layers[:-60]:
    layer.trainable = False

for layer in base_model.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

print("Começando a segunda fase de treinamento")
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-5),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

cb_fase2 = [
    callbacks.EarlyStopping(monitor='val_loss', patience=4, restore_best_weights=True),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-7)
]

history_fase2 = model.fit(train_ds, validation_data=val_ds, epochs=12, callbacks=cb_fase2)
```

---

## Segunda Versão

### O que mudou e por quê
Para resolver o problema da primeira versão, fiz três ajustes principais:
- **Destravei a rede inteira:** Em vez de liberar só o final, deixei toda a rede livre para se adaptar e aprender a enxergar os formatos e detalhes das galáxias desde o início.
- **Aumentei o ritmo inicial de aprendizado:** Isso deu mais liberdade para a rede corrigir os erros mais rápido, em vez de ficar travada.
- **Mais tempo de treino:** Aumentei o limite de 12 para 20 epochs, configurando o programa para diminuir o ritmo automaticamente quando o aprendizado começasse a estabilizar e salvar sempre a melhor versão.

**O que aconteceu:** O resultado subiu de 65,92% para 86,32% de acertos. Até os tipos de galáxias que tinham poucas imagens de exemplo melhoraram de forma significante.

### Resultados
**Acurácia:** 86.32%

| Classe | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| 0: Perturbadas | 0.6330 | 0.4259 | 0.5092 | 162 |
| 1: Em Fusão | 0.9197 | 0.9065 | 0.9130 | 278 |
| 2: Suaves Redondas | 0.9187 | 0.9673 | 0.9423 | 397 |
| 3: Suaves Intermediárias | 0.8959 | 0.9342 | 0.9147 | 304 |
| 4: Suaves Alongadas | 0.8889 | 0.8000 | 0.8421 | 50 |
| 5: Espirais Barradas | 0.8567 | 0.8762 | 0.8663 | 307 |
| 6: Espirais Sem Barra (Fechadas) | 0.7726 | 0.8400 | 0.8049 | 275 |
| 7: Espirais Sem Barra (Abertas) | 0.7920 | 0.7538 | 0.7724 | 394 |
| 8: De Perfil (Sem Bojo) | 0.9517 | 0.9249 | 0.9381 | 213 |
| 9: De Perfil (Com Bojo) | 0.9043 | 0.9751 | 0.9384 | 281 |
| **Accuracy** | | | **0.8632** | **2661** |
| **Macro Avg** | **0.8533** | **0.8404** | **0.8441** | **2661** |
| **Weighted Avg** | **0.8583** | **0.8632** | **0.8590** | **2661** |

### Código da fase 2 da segunda versão
```python
base_model.trainable = True

print("Começando a segunda fase de treinamento")
model.compile(
    optimizer=optimizers.Adam(learning_rate=1e-4),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

cb_fase2 = [
    callbacks.EarlyStopping(monitor='val_accuracy', patience=5, restore_best_weights=True, verbose=1),
    callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=2, min_lr=1e-7, verbose=1)
]

history_fase2 = model.fit(train_ds, validation_data=val_ds, epochs=20, callbacks=cb_fase2)
```

---

## Terceira Versão

### O que mudou e por quê
É o mesmo modelo treinado da segunda versão, mas melhorada a forma de fazer a avaliação final:
- **Testar cada imagem de 4 jeitos diferentes:** Uma galáxia não tem lado certo,se girar ou espelhar a foto, ela continua sendo a mesma galáxia. Na hora do teste, cada imagem é mostrada de 4 formas (original, espelhada na horizontal, espelhada na vertical e girada 90 graus) e tirei a média das 4 respostas do modelo para definir a resposta final.

**O que aconteceu:** Sem nem precisar treinar nada de novo, isso ajudou o modelo a acertar casos em que ele ficava em dúvida, aumentando a acurácia para 87,30%.

### Resultados
**Acurácia (com TTA):** 87.30%

| Classe | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| 0: Perturbadas | 0.6355 | 0.4198 | 0.5056 | 162 |
| 1: Em Fusão | 0.9110 | 0.9209 | 0.9159 | 278 |
| 2: Suaves Redondas | 0.9275 | 0.9673 | 0.9470 | 397 |
| 3: Suaves Intermediárias | 0.9082 | 0.9441 | 0.9258 | 304 |
| 4: Suaves Alongadas | 0.8400 | 0.8400 | 0.8400 | 50 |
| 5: Espirais Barradas | 0.8671 | 0.8925 | 0.8796 | 307 |
| 6: Espirais Sem Barra (Fechadas) | 0.7925 | 0.8473 | 0.8190 | 275 |
| 7: Espirais Sem Barra (Abertas) | 0.8117 | 0.7766 | 0.7938 | 394 |
| 8: De Perfil (Sem Bojo) | 0.9522 | 0.9343 | 0.9431 | 213 |
| 9: De Perfil (Com Bojo) | 0.9226 | 0.9751 | 0.9481 | 281 |
| **Accuracy** | | | **0.8730** | **2661** |
| **Macro Avg** | **0.8568** | **0.8518** | **0.8518** | **2661** |
| **Weighted Avg** | **0.8675** | **0.8730** | **0.8686** | **2661** |

### Código alterado na avaliação
```python
def criar_ds_tta(idxs, transform_fn):
    ds = tf.data.Dataset.from_tensor_slices(images[idxs])
    def processar(images):
        images = tf.image.resize(images, (IMAGE_SIZE, IMAGE_SIZE))
        images = tf.cast(images, tf.float32)
        images = transform_fn(images)
        images = preprocess_input(images)
        return images
    return ds.map(processar, num_parallel_calls=AUTOTUNE).batch(BATCH_SIZE).prefetch(AUTOTUNE)

transformacoes = [
    lambda x: x,
    lambda x: tf.image.flip_left_right(x),
    lambda x: tf.image.flip_up_down(x),
    lambda x: tf.image.rot90(x, k=1),
]

preds_acumuladas = np.zeros((len(test_idx), len(CLASS_NAMES)))

for i, fn in enumerate(transformacoes):
    print(f"TTA {i+1}/{len(transformacoes)}")
    ds_tta = criar_ds_tta(test_idx, fn)
    preds_acumuladas += model.predict(ds_tta, verbose=0)

y_pred_probs = preds_acumuladas / len(transformacoes)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = labels[test_idx]

acuracia = accuracy_score(y_true, y_pred)
print(f"Acurácia (com TTA): {acuracia*100:.2f}%\n")

print("Relatório de Classificação:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(12, 10))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Matriz de Confusão - DenseNet121 (Galaxy10 DECaLS)')
plt.ylabel('Classe Real')
plt.xlabel('Classe Prevista')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()
```
