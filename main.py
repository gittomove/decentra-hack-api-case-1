#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Исправленная ML система рекомендаций с фиксированным набором признаков
Решает проблему несоответствия количества признаков при обучении и предсказании
"""

import pandas as pd
import numpy as np
import os
import glob
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import joblib

class SimpleBankRecommender:
    """Улучшенная версия с фиксированным набором признаков"""
    
    def __init__(self, auto_train=True, data_folder="case 1"):
        self.model = RandomForestClassifier(n_estimators=100, random_state=42)
        self.scaler = StandardScaler()
        self.is_trained = False
        self.data_folder = data_folder
        
        # ФИКСИРОВАННЫЙ список признаков для консистентности
        self.fixed_feature_names = [
            'total_spend', 'avg_transaction', 'transaction_count',
            'travel_spend', 'premium_spend', 'online_spend',
            'travel_pct', 'premium_pct', 'online_pct',
            'transfer_count', 'income', 'outgoing',
            'atm_withdrawals', 'fx_operations',
            'is_vip', 'is_student', 'is_salary',
            'balance_estimate', 'cash_dependency', 'fx_activity',
            # Дополнительные признаки для специфических категорий
            'restaurant_spend', 'taxi_spend', 'hotel_spend',
            'grocery_spend', 'entertainment_spend',
            'p2p_transfers', 'salary_income', 'loan_payments'
        ]
        
        # Продукты банка
        self.products = {
            'travel_card': {'name': 'Карта для путешествий', 'key_features': ['travel', 'taxi']},
            'premium_card': {'name': 'Премиальная карта', 'key_features': ['premium', 'high_balance']},
            'credit_card': {'name': 'Кредитная карта', 'key_features': ['online', 'credit']},
            'fx_exchange': {'name': 'Обмен валют', 'key_features': ['fx', 'international']},
            'deposit': {'name': 'Депозит', 'key_features': ['savings', 'balance']},
            'investments': {'name': 'Инвестиции', 'key_features': ['invest', 'trading']},
        }
        
        # Загружаем сохраненную модель если есть
        if os.path.exists('bank_recommender_model.pkl'):
            try:
                self.load_model()
                print("📂 Загружена сохраненная модель")
            except:
                if auto_train:
                    print("🚀 Автоматическое обучение модели...")
                    self.auto_train_on_data()
        elif auto_train:
            print("🚀 Автоматическое обучение модели...")
            self.auto_train_on_data()
    
    def load_all_client_data(self):
        """Загрузка всех данных клиентов с обработкой ошибок"""
        all_data = []
        
        # Поиск всех файлов транзакций
        transaction_files = glob.glob(os.path.join(self.data_folder, "*transactions*.csv"))
        
        if not transaction_files:
            print(f"⚠️ Не найдены файлы транзакций в папке '{self.data_folder}'")
            return self.generate_synthetic_data()
        
        print(f"📁 Найдено {len(transaction_files)} файлов с транзакциями")
        
        missing_clients = []
        loaded_clients = []
        
        for tx_file in transaction_files:
            try:
                # Получаем номер клиента
                client_num = tx_file.split('client_')[1].split('_')[0]
                
                # Проверяем размер файла
                if os.path.getsize(tx_file) == 0:
                    print(f"⚠️ Пустой файл для клиента {client_num}, пропускаем")
                    missing_clients.append(client_num)
                    continue
                
                # Загружаем транзакции
                tx_df = pd.read_csv(tx_file)
                
                if len(tx_df) == 0:
                    print(f"⚠️ Нет данных в файле клиента {client_num}, пропускаем")
                    missing_clients.append(client_num)
                    continue
                
                # Ищем файл переводов
                tr_file = tx_file.replace('transactions', 'transfers')
                if os.path.exists(tr_file) and os.path.getsize(tr_file) > 0:
                    tr_df = pd.read_csv(tr_file)
                else:
                    tr_df = pd.DataFrame()
                
                # Извлекаем информацию о клиенте
                client_info = {
                    'client_code': int(client_num),
                    'name': tx_df['name'].iloc[0] if 'name' in tx_df.columns else f'Client_{client_num}',
                    'status': tx_df['status'].iloc[0] if 'status' in tx_df.columns else 'стандарт',
                    'city': tx_df['city'].iloc[0] if 'city' in tx_df.columns else 'Алматы',
                    'product': tx_df['product'].iloc[0] if 'product' in tx_df.columns else None
                }
                
                all_data.append({
                    'client_info': client_info,
                    'transactions': tx_df,
                    'transfers': tr_df
                })
                loaded_clients.append(client_num)
                
            except Exception as e:
                print(f"⚠️ Ошибка при загрузке данных клиента {client_num}: {e}")
                missing_clients.append(client_num)
        
        print(f"✅ Успешно загружено: {len(loaded_clients)} клиентов")
        if missing_clients:
            print(f"⚠️ Пропущено клиентов: {missing_clients}")
        
        # Если загружено мало данных, дополняем синтетическими
        if len(all_data) < 30:
            print("⚠️ Загружено мало данных, добавляем синтетические данные для обучения")
            synthetic = self.generate_synthetic_data(30 - len(all_data))
            all_data.extend(synthetic)
        
        return all_data
    
    def generate_synthetic_data(self, count=60):
        """Генерация синтетических данных"""
        print(f"🔧 Генерация {count} синтетических клиентов...")
        synthetic_data = []
        
        categories = ['Такси', 'Путешествия', 'Отели', 'Кафе и рестораны', 
                     'Продукты питания', 'Онлайн услуги', 'Кино', 'Одежда и обувь',
                     'Развлечения', 'Медицина', 'АЗС', 'Спорт']
        
        transfer_types = ['salary_in', 'atm_withdrawal', 'p2p_out', 'card_out',
                         'fx_buy', 'fx_sell', 'loan_payment_out']
        
        products = list(self.products.keys())
        
        for i in range(count):
            # Генерируем профиль клиента
            client_type = np.random.choice(['travel', 'premium', 'online', 'standard'])
            
            # Адаптируем траты под тип клиента
            if client_type == 'travel':
                category_weights = [3, 5, 4, 2, 1, 1, 1, 1, 1, 1, 2, 1]  # Больше такси, путешествий, отелей
                target_product = 'travel_card'
            elif client_type == 'premium':
                category_weights = [2, 1, 2, 5, 2, 1, 2, 3, 2, 1, 1, 1]  # Больше ресторанов
                target_product = 'premium_card'
            elif client_type == 'online':
                category_weights = [1, 1, 1, 2, 2, 5, 4, 1, 3, 1, 1, 1]  # Больше онлайн услуг
                target_product = 'credit_card'
            else:
                category_weights = [1] * len(categories)
                target_product = np.random.choice(products)
            
            # Нормализуем веса
            category_weights = np.array(category_weights) / sum(category_weights)
            
            # Генерируем транзакции
            n_transactions = np.random.randint(50, 200)
            transactions = pd.DataFrame({
                'client_code': [1000 + i] * n_transactions,
                'category': np.random.choice(categories, n_transactions, p=category_weights),
                'amount': np.random.exponential(15000, n_transactions) * np.random.uniform(0.5, 2, n_transactions),
                'date': pd.date_range('2024-01-01', periods=n_transactions, freq='D')
            })
            
            # Генерируем переводы
            n_transfers = np.random.randint(10, 50)
            transfers = pd.DataFrame({
                'client_code': [1000 + i] * n_transfers,
                'type': np.random.choice(transfer_types, n_transfers),
                'direction': ['in' if t.endswith('_in') else 'out' for t in np.random.choice(transfer_types, n_transfers)],
                'amount': np.random.exponential(50000, n_transfers),
                'date': pd.date_range('2024-01-01', periods=n_transfers, freq='W')
            })
            
            synthetic_data.append({
                'client_info': {
                    'client_code': 1000 + i,
                    'name': f'Synthetic_{i+1}',
                    'status': np.random.choice(['студент', 'зп', 'вип']),
                    'city': np.random.choice(['Алматы', 'Астана']),
                    'product': target_product
                },
                'transactions': transactions,
                'transfers': transfers
            })
        
        return synthetic_data
    
    def extract_features(self, transactions, transfers, client_info=None):
        """Извлечение ФИКСИРОВАННОГО набора признаков"""
        # Инициализируем все признаки нулями
        features = {name: 0.0 for name in self.fixed_feature_names}
        
        # Базовые метрики транзакций
        if len(transactions) > 0:
            features['total_spend'] = float(transactions['amount'].sum())
            features['avg_transaction'] = float(transactions['amount'].mean())
            features['transaction_count'] = float(len(transactions))
            
            # Категориальные траты
            if 'category' in transactions.columns:
                category_spend = transactions.groupby('category')['amount'].sum()
                
                # Путешествия
                travel_cats = ['Путешествия', 'Такси', 'Отели']
                features['travel_spend'] = float(sum(category_spend.get(cat, 0) for cat in travel_cats))
                features['taxi_spend'] = float(category_spend.get('Такси', 0))
                features['hotel_spend'] = float(category_spend.get('Отели', 0))
                
                # Премиум
                premium_cats = ['Кафе и рестораны', 'Ювелирные украшения', 'Косметика и Парфюмерия']
                features['premium_spend'] = float(sum(category_spend.get(cat, 0) for cat in premium_cats))
                features['restaurant_spend'] = float(category_spend.get('Кафе и рестораны', 0))
                
                # Онлайн
                online_cats = ['Играем дома', 'Смотрим дома', 'Едим дома', 'Кино', 'Онлайн услуги']
                features['online_spend'] = float(sum(category_spend.get(cat, 0) for cat in online_cats))
                
                # Другие категории
                features['grocery_spend'] = float(category_spend.get('Продукты питания', 0))
                features['entertainment_spend'] = float(category_spend.get('Развлечения', 0))
                
                # Процентные соотношения
                total = features['total_spend']
                if total > 0:
                    features['travel_pct'] = features['travel_spend'] / total
                    features['premium_pct'] = features['premium_spend'] / total
                    features['online_pct'] = features['online_spend'] / total
        
        # Метрики переводов
        if len(transfers) > 0:
            features['transfer_count'] = float(len(transfers))
            
            if 'direction' in transfers.columns:
                features['income'] = float(transfers[transfers['direction'] == 'in']['amount'].sum())
                features['outgoing'] = float(transfers[transfers['direction'] == 'out']['amount'].sum())
            
            if 'type' in transfers.columns:
                type_sums = transfers.groupby('type')['amount'].sum()
                features['atm_withdrawals'] = float(type_sums.get('atm_withdrawal', 0))
                features['p2p_transfers'] = float(type_sums.get('p2p_out', 0))
                features['salary_income'] = float(type_sums.get('salary_in', 0))
                features['loan_payments'] = float(type_sums.get('loan_payment_out', 0))
                
                # FX операции
                fx_types = ['fx_buy', 'fx_sell']
                features['fx_operations'] = float(sum(type_sums.get(t, 0) for t in fx_types))
        
        # Информация о клиенте
        if client_info:
            status = str(client_info.get('status', '')).lower()
            features['is_vip'] = 1.0 if 'вип' in status or 'premium' in status else 0.0
            features['is_student'] = 1.0 if 'студ' in status else 0.0
            features['is_salary'] = 1.0 if 'зп' in status or 'salary' in status else 0.0
        
        # Производные признаки
        features['balance_estimate'] = features['income'] - features['outgoing']
        
        if features['total_spend'] > 0:
            features['cash_dependency'] = features['atm_withdrawals'] / features['total_spend']
            features['fx_activity'] = features['fx_operations'] / features['total_spend']
        
        return features
    
    def auto_train_on_data(self):
        """Автоматическое обучение с обработкой ошибок"""
        try:
            # Загружаем все данные
            all_data = self.load_all_client_data()
            
            if not all_data:
                print("❌ Нет данных для обучения!")
                return False
            
            # Подготовка данных для обучения
            X = []
            y = []
            
            for client_data in all_data:
                # Извлекаем признаки
                features = self.extract_features(
                    client_data['transactions'],
                    client_data['transfers'],
                    client_data['client_info']
                )
                
                # ВАЖНО: используем фиксированный порядок признаков
                feature_vector = [features[name] for name in self.fixed_feature_names]
                X.append(feature_vector)
                
                # Целевая переменная
                target_product = client_data['client_info'].get('product')
                if not target_product or target_product not in self.products:
                    # Определяем продукт на основе паттернов
                    target_product = self.infer_product_from_patterns(features)
                y.append(target_product)
            
            # Преобразуем в numpy массивы
            X = np.array(X, dtype=np.float32)
            
            # Проверка размерности
            print(f"📐 Размерность данных: {X.shape}")
            
            # Нормализация
            self.scaler = StandardScaler()  # Создаем новый scaler
            X_scaled = self.scaler.fit_transform(X)
            
            # Обучение модели
            self.model.fit(X_scaled, y)
            self.is_trained = True
            
            print(f"✅ Модель обучена на {len(X)} клиентах")
            print(f"📊 Использовано {len(self.fixed_feature_names)} признаков")
            
            # Сохраняем модель
            self.save_model()
            
            return True
            
        except Exception as e:
            print(f"❌ Ошибка при обучении: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def infer_product_from_patterns(self, features):
        """Определение продукта на основе паттернов"""
        # Простые правила для определения продукта
        if features.get('travel_pct', 0) > 0.2:
            return 'travel_card'
        elif features.get('premium_pct', 0) > 0.25 and features.get('is_vip', 0):
            return 'premium_card'
        elif features.get('online_pct', 0) > 0.3:
            return 'credit_card'
        elif features.get('fx_activity', 0) > 0.1:
            return 'fx_exchange'
        elif features.get('balance_estimate', 0) > 1000000:
            return 'deposit'
        else:
            return np.random.choice(list(self.products.keys()))
    
    def predict(self, transactions, transfers, client_info=None):
        """Предсказание с обработкой несоответствия признаков"""
        if not self.is_trained:
            print("⚠️ Модель не обучена, использую rule-based подход...")
            return self.rule_based_predict(transactions, transfers, client_info)
        
        try:
            # Извлекаем признаки
            features = self.extract_features(transactions, transfers, client_info)
            
            # ВАЖНО: используем тот же фиксированный порядок признаков
            feature_vector = [features[name] for name in self.fixed_feature_names]
            X = np.array([feature_vector], dtype=np.float32)
            
            # Проверка размерности
            if X.shape[1] != len(self.fixed_feature_names):
                print(f"⚠️ Несоответствие признаков: {X.shape[1]} vs {len(self.fixed_feature_names)}")
                return self.rule_based_predict(transactions, transfers, client_info)
            
            # Нормализация
            X_scaled = self.scaler.transform(X)
            
            # Предсказание
            prediction = self.model.predict(X_scaled)[0]
            
            # Вероятности
            if hasattr(self.model, 'predict_proba'):
                probabilities = self.model.predict_proba(X_scaled)[0]
                confidence = max(probabilities)
            else:
                confidence = 0.75
            
            # Расчет выгоды
            benefit = self.calculate_benefit(prediction, features)
            
            return {
                'product_id': prediction,
                'product_name': self.products.get(prediction, {}).get('name', prediction),
                'confidence': confidence,
                'monthly_benefit': benefit,
                'features': features
            }
            
        except Exception as e:
            print(f"⚠️ Ошибка при предсказании: {e}")
            print("Переключаюсь на rule-based подход...")
            return self.rule_based_predict(transactions, transfers, client_info)
    
    def rule_based_predict(self, transactions, transfers, client_info):
        """Rule-based метод как fallback"""
        features = self.extract_features(transactions, transfers, client_info)
        
        scores = {}
        
        # Карта для путешествий
        scores['travel_card'] = features.get('travel_pct', 0) * 100
        
        # Премиальная карта
        scores['premium_card'] = (
            features.get('premium_pct', 0) * 50 +
            features.get('is_vip', 0) * 30 +
            (20 if features.get('balance_estimate', 0) > 3000000 else 0)
        )
        
        # Кредитная карта
        scores['credit_card'] = (
            features.get('online_pct', 0) * 60 +
            features.get('is_student', 0) * 20 +
            (20 if features.get('balance_estimate', 0) < 500000 else 0)
        )
        
        # Обмен валют
        scores['fx_exchange'] = features.get('fx_activity', 0) * 100
        
        # Депозит
        scores['deposit'] = (
            (50 if features.get('balance_estimate', 0) > 1000000 else 0) +
            (1 - features.get('cash_dependency', 0)) * 50
        )
        
        # Инвестиции
        scores['investments'] = (
            features.get('is_vip', 0) * 40 +
            (60 if features.get('balance_estimate', 0) > 5000000 else 0)
        )
        
        # Выбираем лучший продукт
        if not scores or all(v == 0 for v in scores.values()):
            # Если все scores нулевые, выбираем базовый продукт
            best_product = 'credit_card'
            confidence = 0.5
        else:
            best_product = max(scores, key=scores.get)
            max_score = max(scores.values())
            confidence = min(max_score / 100, 0.95) if max_score > 0 else 0.5
        
        benefit = self.calculate_benefit(best_product, features)
        
        return {
            'product_id': best_product,
            'product_name': self.products.get(best_product, {}).get('name', best_product),
            'confidence': confidence,
            'monthly_benefit': benefit,
            'features': features,
            'all_scores': scores,
            'method': 'rule-based'
        }
    
    def calculate_benefit(self, product_id, features):
        """Расчет ожидаемой месячной выгоды"""
        monthly_spend = features.get('total_spend', 0) / 3  # За месяц
        
        benefits = {
            'travel_card': features.get('travel_spend', 0) * 0.04 / 3,
            'premium_card': min(monthly_spend * 0.03, 100000),
            'credit_card': features.get('online_spend', 0) * 0.10 / 3,
            'deposit': features.get('balance_estimate', 0) * 0.15 / 12 if features.get('balance_estimate', 0) > 0 else 0,
            'fx_exchange': features.get('fx_operations', 0) * 0.0015 / 3,
            'investments': features.get('balance_estimate', 0) * 0.20 / 12 if features.get('balance_estimate', 0) > 1000000 else 0
        }
        
        return benefits.get(product_id, monthly_spend * 0.02)
    
    def save_model(self, filename='bank_recommender_model.pkl'):
        """Сохранение модели"""
        model_data = {
            'model': self.model,
            'scaler': self.scaler,
            'fixed_feature_names': self.fixed_feature_names,
            'is_trained': self.is_trained,
            'products': self.products
        }
        joblib.dump(model_data, filename)
        print(f"💾 Модель сохранена в {filename}")
    
    def load_model(self, filename='bank_recommender_model.pkl'):
        """Загрузка модели"""
        if os.path.exists(filename):
            try:
                model_data = joblib.load(filename)
                self.model = model_data['model']
                self.scaler = model_data['scaler']
                self.fixed_feature_names = model_data['fixed_feature_names']
                self.is_trained = model_data['is_trained']
                self.products = model_data.get('products', self.products)
                return True
            except Exception as e:
                print(f"⚠️ Ошибка при загрузке модели: {e}")
                return False
        return False


# Функция для быстрого тестирования
def test_system():
    """Тестирование системы"""
    print("🧪 Тестирование системы рекомендаций\n")
    
    # Создаем рекомендатель
    recommender = SimpleBankRecommender(auto_train=True, data_folder="case 1")
    
    # Тестовые данные
    test_transactions = pd.DataFrame({
        'category': ['Такси'] * 10 + ['Кафе и рестораны'] * 5 + ['Продукты питания'] * 15,
        'amount': np.random.uniform(1000, 30000, 30)
    })
    
    test_transfers = pd.DataFrame({
        'type': ['salary_in'] * 2 + ['atm_withdrawal'] * 3,
        'direction': ['in'] * 2 + ['out'] * 3,
        'amount': [300000] * 2 + [50000] * 3
    })
    
    test_client = {
        'client_code': 999,
        'status': 'зп',
        'city': 'Алматы'
    }
    
    # Получаем рекомендацию
    result = recommender.predict(test_transactions, test_transfers, test_client)
    
    print(f"✅ Рекомендация: {result['product_name']}")
    print(f"📊 Уверенность: {result['confidence']:.1%}")
    print(f"💰 Выгода: {result['monthly_benefit']:,.0f} ₸/мес")
    
    if 'method' in result:
        print(f"📝 Метод: {result['method']}")
    
    print("\n✨ Тест завершен успешно!")


if __name__ == "__main__":
    test_system()