import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler



dados = pd.read_excel("Online Retail.xlsx")


# Mostrando informações iniciais da base
print("Primeiras linhas da base:")
print(dados.head())

print("\nQuantidade de linhas e colunas da base original:")
print(dados.shape)

print("\nValores nulos em cada coluna:")
print(dados.isnull().sum())


# 3. Limpando os dados
# Remove linhas que não têm identificação do cliente
dados = dados.dropna(subset=["CustomerID"])

# Remove compras com quantidade menor ou igual a zero
dados = dados[dados["Quantity"] > 0]

# Remove produtos com preco menor ou igual a zero
dados = dados[dados["UnitPrice"] > 0]


print("\nQuantidade de linhas e colunas depois da limpeza:")
print(dados.shape)


# Criando uma nova coluna com o valor total de cada item vendido
# TotalPrice = quantidade comprada * preço unitário
dados["TotalPrice"] = dados["Quantity"] * dados["UnitPrice"]


# Criando uma tabela resumida por cliente

clientes = dados.groupby("CustomerID").agg({
    "InvoiceNo": "nunique",
    "TotalPrice": "sum"
})


# Renomeando as colunas para nomes mais simples
clientes.columns = ["Quantidade_Compras", "Valor_Total_Gasto"]


print("\nPrimeiras linhas da tabela de clientes:")
print(clientes.head())

print("\nResumo estatístico dos clientes:")
print(clientes.describe())


# Preparando os dados para o K-Means
# O algoritmo vai usar quantidade de compras e valor total gasto
x = clientes[["Quantidade_Compras", "Valor_Total_Gasto"]]


# Padronizando os dados
padronizador = StandardScaler()
x_padronizado = padronizador.fit_transform(x)


# Algoritmo K-Means
# Aqui escolhemos 4 grupos de clientes
modelo = KMeans(n_clusters=4, random_state=42, n_init=10)

# O algoritmo cria os grupos e salva o número do grupo em uma nova coluna
clientes["Cluster"] = modelo.fit_predict(x_padronizado)


# 9. Mostrando os resultados
print("\nMédia de cada grupo encontrado:")
print(clientes.groupby("Cluster")[["Quantidade_Compras", "Valor_Total_Gasto"]].mean())

print("\nQuantidade de clientes em cada grupo:")
print(clientes["Cluster"].value_counts())


# 10. Gerando grafico
plt.scatter(
    clientes["Quantidade_Compras"],
    clientes["Valor_Total_Gasto"],
    c=clientes["Cluster"]
)

plt.xlabel("Quantidade de compras")
plt.ylabel("Valor total gasto")
plt.title("Segmentação de clientes com K-Means")
plt.show()


# 11. Salvando o resultado em um novo arquivo CSV
clientes.to_csv("clientes_segmentados.csv")

print("\nArquivo 'clientes_segmentados.csv' criado com sucesso!")