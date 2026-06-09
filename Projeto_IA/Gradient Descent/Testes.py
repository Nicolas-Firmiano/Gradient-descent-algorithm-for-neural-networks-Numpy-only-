import numpy as np
import Gradient_descent as G
import pandas as pd
import cv2
import Projeto_IA.Suporte_GD as sg

#aux = np.zeros((28,28))
df = pd.read_csv(r'C:\Users\Win10\Downloads\train.csv\train.csv')

#teste = {'X1':[0,0,1,1], 'Y2':[0,1,0,1], 'Y':[0,1,1,0]}
#df = pd.DataFrame(teste)
#print(df)

#desenho = sg.desenho()
#print(desenho)


dados = np.array(df)
#print(dados[0])
#n, m = dados.shape
aux = dados.T
dados_entrada = aux[1:]
print(dados_entrada.shape)
dados_saida  = aux[0]
a = dados_entrada.T
b = (a[:,1:]/255).astype(np.float32)
print(b[0])
print(dados_saida)

#primeiro_digito = dados_entrada.T[20] # Isso é um vetor de 784 elementos

#imagem = desenho.reshape((28, 28)).astype(np.uint8)
##print(f"O número real (label) é: {dados_saida[20]}")
#imagem_grande = cv2.resize(imagem, (280, 280), interpolation=cv2.INTER_NEAREST)
#cv2.imshow('Dígito MNIST', imagem_grande)
#cv2.waitKey(0)
#cv2.destroyAllWindows()


#modelo.inicializar_rede()
#G.foward_prop(modelo, [1,1,0])
#error_L = G.erro_output(modelo, [1,0,1,1,0], modelo.sigma_linha[2])
#erro_camadas = G.back_prop(modelo, error_L)

#grad_w = G.formacao_gradiente_w(erro_camadas, modelo, [1,1,0])
#print('grad_W',grad_w)
#print('pesos', modelo.pesos)

#modelo = G.rede(1, [2, 2, 1])
#dados_saida = dados.T[0]
#dados_entrada = dados.T[1:].T
#print(dados_entrada)
#print(dados_saida)
#G.otimizacao(modelo, dados_entrada,  dados_saida, 1, 2, 1000)

#print(G.teste_rede(modelo, np.array([0,0])))
