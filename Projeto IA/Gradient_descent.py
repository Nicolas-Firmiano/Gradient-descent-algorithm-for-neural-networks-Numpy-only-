import numpy as np

class rede():
    def __init__(self,camadas, lista_nos):
        self.pesos = [None]*(camadas+1)
        self.bias = [None]*(camadas+1)
        self.valor_nos = [None]*(camadas+1)
        self.sigma_linha = [None]*(camadas+1)
        self.camadas = camadas
        self.lista_nos = lista_nos
        
    def inicializar_rede(self):
        for i in range(self.camadas+1):
            self.pesos[i] = np.random.randn(self.lista_nos[i+1], self.lista_nos[i])
            self.bias[i] = np.random.randn(self.lista_nos[i+1])
            self.valor_nos[i] = np.zeros(self.lista_nos[i+1])
            self.sigma_linha[i] = np.zeros(self.lista_nos[i+1])
    
    def Z(self, dados, l):
        if dados is None:
          return np.matmul(self.pesos[l],self.valor_nos[l-1]) + self.bias[l]
        else:

            return  np.matmul(self.pesos[0],dados) + self.bias[0]

def foward_prop(rede, input):
        
    for i in range(rede.camadas +1):
        if i==0:
            Z_linha = rede.Z(input,0)
            rede.valor_nos[0] = a(Z_linha)
            rede.sigma_linha[0] = sigma_fun_linha(rede.valor_nos[0])
        else:
            Z_linha = rede.Z(None,i)
            rede.valor_nos[i] = a(Z_linha)
            rede.sigma_linha[i] = sigma_fun_linha(rede.valor_nos[i])

def teste_rede(rede, input):

    for i in range(rede.camadas +1):
        if i==0:
            Z_linha = rede.Z(input,0)
            rede.valor_nos[0] = a(Z_linha)
        else:
            Z_linha = rede.Z(None,i)
            rede.valor_nos[i] = a(Z_linha)
    return rede.valor_nos[rede.camadas]
    
    
def erro_output(rede, dados_resultado, sigma_fun_linha):
    return 2*(rede.valor_nos[rede.camadas] - dados_resultado)*sigma_fun_linha

def back_prop(rede, erro_saida):
    erro_camada = [None]*(rede.camadas +1)
    erro_camada[rede.camadas] = erro_saida
    for i in range(rede.camadas-1,-1,-1):
        erro_camada[i] = np.matmul((rede.pesos[i+1].T), erro_camada[i+1]) * rede.sigma_linha[i]
    return erro_camada

def sigma_fun(x):
    return 1/(1+np.exp(-x))

def sigma_fun_linha(sigma_fun_x):
    return  sigma_fun_x * (1 - sigma_fun_x)

def a(Z):
    return sigma_fun(Z)         

def formacao_gradiente_w(erro_camada, rede, dados_entrada):
    gradiente_por_camadas = [None]*(rede.camadas+1)
    for i in range(rede.camadas+1):
        if i == 0:
            erro = erro_camada[i]
            aux = erro[:, np.newaxis]
            gradiente_por_camadas[i] =  aux*dados_entrada
        else:
            erro = erro_camada[i]
            aux = erro[:, np.newaxis]
            gradiente_por_camadas[i] =  aux*rede.valor_nos[i-1]
    return gradiente_por_camadas

def teste_acuracia(resultado, Y):
    return np.sum(resultado == Y)/len(resultado)   #Em np se np.array([1,2,3]) == np.array([1,3,2]), retorna [1,0,0]

#def atualizacao_pesos(rede, mini_batch, ):
    #grad_mini_batch = 

def otimizacao(rede, dados_entrada,  dados_saida, mi, tamanho_minibatch, quantas_vezes):

    rede.inicializar_rede()
    cont_inter = 0

    for j in range(quantas_vezes):
        indices = np.random.permutation(len(dados_entrada))
        for i in range(0,len(indices),tamanho_minibatch):

            #Criei os minibathc's iterando sobre indices em ordem aletória e criando subconjuntos de tamanho dos minibatch's e pegando aqueles dados da ordem dos indices
            aux = indices[i: i+tamanho_minibatch]
            X_minibatch = dados_entrada[aux]
            Y_minibatch = dados_saida[aux]

            #Serve para calcular a soma de todas as matrizes grad para futuramente calcular sua média 
            gradiente_acumulado_w = [np.zeros_like(p) for p in rede.pesos]
            gradiente_acumulado_b = [np.zeros_like(p) for p in rede.bias]

            for dado_inp, dado_out in zip(X_minibatch, Y_minibatch):

                foward_prop(rede, dado_inp)
                erro_L = erro_output(rede, dado_out, rede.sigma_linha[rede.camadas])
                erro_camadas = back_prop(rede, erro_L)
                gradiente_por_camadas = formacao_gradiente_w(erro_camadas, rede, dado_inp)

                for l in range(rede.camadas +1):
                    gradiente_acumulado_w[l] += gradiente_por_camadas[l]
                    gradiente_acumulado_b[l] += erro_camadas[l]

            

            for l in range(rede.camadas +1):
                rede.pesos[l] -= mi * (gradiente_acumulado_w[l]/tamanho_minibatch) 
                rede.bias[l] -= mi * (gradiente_acumulado_b[l]/tamanho_minibatch)
            
            #Usa a função teste_acuracia para para testar a percentagem de previsões corretas no no último mini
            if (cont_inter%10) == 0:
                print('iteração: ', cont_inter)
                aux1 = np.zeros(tamanho_minibatch)
                aux2 = np.zeros(tamanho_minibatch)
                for k in range(tamanho_minibatch):
                    aux1[k] = np.argmax(teste_rede(rede, X_minibatch[k]))
                    aux2[k] = np.argmax(Y_minibatch[k])
                print('acurácia: ', teste_acuracia(aux1, aux2))
            cont_inter += 1